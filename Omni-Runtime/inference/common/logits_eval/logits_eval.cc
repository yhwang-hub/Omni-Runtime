#include "Omni-Runtime/inference/common/logits_eval/logits_eval.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace {

constexpr char kLogitsFileMagic[8] = {'O', 'M', 'N', 'I', 'L', 'G', 'T', '1'};
constexpr uint32_t kLogitsFileVersion = 1U;

bool SetErr(std::string *const error_message, const std::string &msg) {
  if (error_message != nullptr) {
    *error_message = msg;
  }
  return false;
}

} // namespace

float Float16BitsToFloat32(const uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16;
  const uint32_t exp = (bits >> 10) & 0x1FU;
  const uint32_t frac = bits & 0x03FFU;
  uint32_t out = 0U;
  if (exp == 0U) {
    if (frac == 0U) {
      out = sign;
    } else {
      uint32_t mant = frac;
      int32_t shift = -14;
      while ((mant & 0x0400U) == 0U) {
        mant <<= 1;
        --shift;
      }
      mant &= 0x03FFU;
      out = sign | (static_cast<uint32_t>(shift + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31U) {
    out = sign | 0x7F800000U | (frac << 13);
  } else {
    out = sign | ((exp + 112U) << 23) | (frac << 13);
  }
  float value = 0.0F;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

uint16_t Float32ToFloat16Bits(const float value) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
  const uint32_t frac = bits & 0x007FFFFFU;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7C00U | (frac != 0U ? 0x0200U : 0U));
  }
  if (exp > 15) {
    // Clamp overflow to max finite FP16 (65504) so softmax/KL never encounters spurious Inf.
    return static_cast<uint16_t>(sign | 0x7BFFU);
  }
  if (exp < -24) {
    return sign;
  }
  if (exp < -14) {
    const uint32_t shift = static_cast<uint32_t>(-14 - exp);
    const uint32_t sub = (0x00800000U | frac) >> (shift + 13U);
    return static_cast<uint16_t>(sign | sub);
  }
  const uint32_t rounded_frac = frac + 0x00001000U;
  int32_t half_exp = exp + 15;
  uint32_t half_frac = rounded_frac >> 13;
  if (half_frac >= 0x0400U) {
    half_frac = 0U;
    ++half_exp;
    if (half_exp >= 31) {
      return static_cast<uint16_t>(sign | 0x7BFFU);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exp) << 10) | half_frac);
}

float BFloat16BitsToFloat32(const uint16_t bits) {
  const uint32_t out = static_cast<uint32_t>(bits) << 16;
  float value = 0.0F;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

bool CopyLogitsBufferToFloat32(const memory::Buffer &logits_buffer,
                               const backend::ScalarType dtype, const int32_t rows,
                               const int32_t vocab_size, std::vector<float> *const out_logits,
                               std::string *const error_message) {
  if (out_logits == nullptr || rows <= 0 || vocab_size <= 0) {
    SetErr(error_message, "invalid logits readback dimensions");
    return false;
  }
  const size_t total_elements = static_cast<size_t>(rows) * static_cast<size_t>(vocab_size);
  const size_t elem_bytes = backend::ElementBytes(dtype);
  const size_t required_bytes = total_elements * elem_bytes;
  if (elem_bytes == 0U || logits_buffer.size_bytes() < required_bytes) {
    SetErr(error_message, "logits buffer smaller than requested readback");
    return false;
  }
  out_logits->resize(total_elements);
  if (dtype == backend::ScalarType::kFloat32) {
    if (!logits_buffer.CopyToHost(required_bytes, out_logits->data())) {
      SetErr(error_message, "failed to copy FP32 logits to host");
      return false;
    }
    return true;
  }
  std::vector<uint16_t> raw(total_elements);
  if (!logits_buffer.CopyToHost(required_bytes, raw.data())) {
    SetErr(error_message, "failed to copy half-precision logits to host");
    return false;
  }
  if (dtype == backend::ScalarType::kBFloat16) {
    for (size_t i = 0U; i < total_elements; ++i) {
      (*out_logits)[i] = BFloat16BitsToFloat32(raw[i]);
    }
    return true;
  }
  if (dtype == backend::ScalarType::kFloat16) {
    for (size_t i = 0U; i < total_elements; ++i) {
      (*out_logits)[i] = Float16BitsToFloat32(raw[i]);
    }
    return true;
  }
  SetErr(error_message, "unsupported logits scalar type");
  return false;
}

bool ScoreLogitsRow(const float *const logits, const int32_t vocab_size,
                    const int32_t target_token_id, double *const nll_out,
                    int32_t *const argmax_out) {
  if (logits == nullptr || vocab_size <= 0 || target_token_id < 0 ||
      target_token_id >= vocab_size || nll_out == nullptr || argmax_out == nullptr) {
    return false;
  }
  double max_val = -std::numeric_limits<double>::infinity();
  int32_t best_id = 0;
  for (int32_t v = 0; v < vocab_size; ++v) {
    const double val = static_cast<double>(logits[v]);
    if (std::isnan(val)) {
      return false;
    }
    if (val > max_val) {
      max_val = val;
      best_id = v;
    }
  }
  double sum_exp = 0.0;
  for (int32_t v = 0; v < vocab_size; ++v) {
    sum_exp += std::exp(static_cast<double>(logits[v]) - max_val);
  }
  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
    return false;
  }
  const double log_z = max_val + std::log(sum_exp);
  *nll_out = log_z - static_cast<double>(logits[target_token_id]);
  *argmax_out = best_id;
  return std::isfinite(*nll_out);
}

bool CompareLogitsRows(const float *const ref_logits, const float *const cand_logits,
                       const int32_t vocab_size, const int32_t target_token_id,
                       LogitsRowComparison *const comparison) {
  if (ref_logits == nullptr || cand_logits == nullptr || vocab_size <= 0 ||
      target_token_id < 0 || target_token_id >= vocab_size || comparison == nullptr) {
    return false;
  }
  double ref_max = -std::numeric_limits<double>::infinity();
  double cand_max = -std::numeric_limits<double>::infinity();
  int32_t ref_best = 0;
  int32_t cand_best = 0;
  double max_abs_diff = 0.0;
  for (int32_t v = 0; v < vocab_size; ++v) {
    const double r = static_cast<double>(ref_logits[v]);
    const double c = static_cast<double>(cand_logits[v]);
    if (std::isnan(r) || std::isnan(c)) {
      return false;
    }
    if (r > ref_max) {
      ref_max = r;
      ref_best = v;
    }
    if (c > cand_max) {
      cand_max = c;
      cand_best = v;
    }
    const double diff = std::abs(r - c);
    if (diff > max_abs_diff) {
      max_abs_diff = diff;
    }
  }
  double ref_sum_exp = 0.0;
  double cand_sum_exp = 0.0;
  for (int32_t v = 0; v < vocab_size; ++v) {
    ref_sum_exp += std::exp(static_cast<double>(ref_logits[v]) - ref_max);
    cand_sum_exp += std::exp(static_cast<double>(cand_logits[v]) - cand_max);
  }
  if (!(ref_sum_exp > 0.0) || !(cand_sum_exp > 0.0)) {
    return false;
  }
  const double ref_log_z = ref_max + std::log(ref_sum_exp);
  const double cand_log_z = cand_max + std::log(cand_sum_exp);

  double kld = 0.0;
  const double cand_at_ref_best = static_cast<double>(cand_logits[ref_best]);
  int32_t cand_greater_than_ref_best = 0;
  for (int32_t v = 0; v < vocab_size; ++v) {
    const double log_p = static_cast<double>(ref_logits[v]) - ref_log_z;
    const double log_q = static_cast<double>(cand_logits[v]) - cand_log_z;
    const double p = std::exp(log_p);
    kld += p * (log_p - log_q);
    if (static_cast<double>(cand_logits[v]) > cand_at_ref_best) {
      ++cand_greater_than_ref_best;
    }
  }
  *comparison = LogitsRowComparison{};
  comparison->kl_divergence_nats = std::max(0.0, kld);
  comparison->ref_nll = ref_log_z - static_cast<double>(ref_logits[target_token_id]);
  comparison->cand_nll = cand_log_z - static_cast<double>(cand_logits[target_token_id]);
  comparison->delta_nll = comparison->cand_nll - comparison->ref_nll;
  comparison->max_abs_diff = max_abs_diff;
  comparison->ref_top1 = ref_best;
  comparison->cand_top1 = cand_best;
  comparison->is_top1_match = (ref_best == cand_best);
  comparison->is_top5_match = (cand_greater_than_ref_best < 5);
  return std::isfinite(comparison->kl_divergence_nats) && std::isfinite(comparison->delta_nll);
}

bool RunLogitsEvaluationLoop(const LogitsEvalRequest &request,
                             const std::vector<int32_t> &tokens, const LogitsEvalHooks &hooks,
                             LogitsEvalResult *const result, std::string *const error_message) {
  const bool use_batched_eval =
      static_cast<bool>(hooks.eval_logits_chunk) && hooks.max_eval_chunk_tokens >= 2;
  if (result == nullptr || hooks.vocabulary_size <= 0 || !hooks.prefill_prefix ||
      (!use_batched_eval &&
       (hooks.logits_buffer == nullptr || hooks.max_verify_tokens < 2 || !hooks.verify_chunk ||
        !hooks.commit_chunk || !hooks.decode_single))) {
    SetErr(error_message, "invalid logits evaluation hooks");
    return false;
  }
  const int32_t total_tokens = static_cast<int32_t>(tokens.size());
  if (total_tokens < 2) {
    SetErr(error_message, "logits evaluation requires at least 2 tokens");
    return false;
  }
  if (request.eval_start_index < 0 || request.eval_start_index >= total_tokens - 1) {
    SetErr(error_message, "eval_start_index out of range for token sequence");
    return false;
  }

  *result = LogitsEvalResult{};
  result->token_ids = tokens;
  result->vocabulary_size = hooks.vocabulary_size;
  result->backend_name = hooks.backend_name;

  std::vector<float> logits_host;
  auto score_rows = [&](const memory::Buffer &logits_buf, const int32_t start_pos,
                        const int32_t row_count) -> bool {
    if (!CopyLogitsBufferToFloat32(logits_buf, hooks.scalar_type, row_count, hooks.vocabulary_size,
                                   &logits_host, error_message)) {
      return false;
    }
    std::vector<double> row_nlls(static_cast<size_t>(row_count), 0.0);
    std::vector<int32_t> row_argmax(static_cast<size_t>(row_count), -1);
    std::atomic<bool> has_error{false};
    const auto score_range = [&](const int32_t begin_r, const int32_t end_r) {
      for (int32_t r = begin_r; r < end_r; ++r) {
        if (has_error.load(std::memory_order_relaxed)) {
          return;
        }
        const int32_t pos = start_pos + r;
        const int32_t target = tokens[static_cast<size_t>(pos + 1)];
        const float *const row_ptr =
            logits_host.data() + static_cast<size_t>(r) * static_cast<size_t>(hooks.vocabulary_size);
        if (!ScoreLogitsRow(row_ptr, hooks.vocabulary_size, target,
                            &row_nlls[static_cast<size_t>(r)],
                            &row_argmax[static_cast<size_t>(r)])) {
          has_error.store(true, std::memory_order_relaxed);
          return;
        }
      }
    };
    const int32_t hw_threads =
        static_cast<int32_t>(std::max(1U, std::thread::hardware_concurrency()));
    const int32_t num_threads =
        row_count >= 4 ? std::min({row_count, hw_threads, 8}) : 1;
    if (num_threads <= 1) {
      score_range(0, row_count);
    } else {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(num_threads));
      for (int32_t t = 0; t < num_threads; ++t) {
        const int32_t b = (row_count * t) / num_threads;
        const int32_t e = (row_count * (t + 1)) / num_threads;
        workers.emplace_back(score_range, b, e);
      }
      for (auto &w : workers) {
        w.join();
      }
    }
    if (has_error.load(std::memory_order_relaxed)) {
      SetErr(error_message, "failed to score logits row (NaN/Inf or invalid target token id)");
      return false;
    }
    for (int32_t r = 0; r < row_count; ++r) {
      const int32_t pos = start_pos + r;
      const int32_t target = tokens[static_cast<size_t>(pos + 1)];
      result->total_nll += row_nlls[static_cast<size_t>(r)];
      ++result->evaluated_token_count;
      if (row_argmax[static_cast<size_t>(r)] == target) {
        ++result->top1_hit_count;
      }
      if (request.logits_callback) {
        const float *const row_ptr =
            logits_host.data() + static_cast<size_t>(r) * static_cast<size_t>(hooks.vocabulary_size);
        if (!request.logits_callback(pos, target, row_ptr, hooks.vocabulary_size)) {
          result->is_cancelled = true;
          return true;
        }
      }
    }
    return true;
  };

  const int32_t last_pred_pos = total_tokens - 2;
  if (use_batched_eval) {
    if (request.eval_start_index > 0) {
      std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + request.eval_start_index);
      double prefix_ms = 0.0;
      if (!hooks.prefill_prefix(prefix, &prefix_ms)) {
        return false;
      }
      result->eval_time_ms += prefix_ms;
    }
    for (int32_t pos = request.eval_start_index; pos <= last_pred_pos;) {
      const int32_t remaining = last_pred_pos - pos + 1;
      const int32_t chunk_len = std::min(hooks.max_eval_chunk_tokens, remaining);
      std::vector<int32_t> chunk(tokens.begin() + pos, tokens.begin() + pos + chunk_len);
      const memory::Buffer *chunk_logits = nullptr;
      double chunk_ms = 0.0;
      if (!hooks.eval_logits_chunk(chunk, pos, &chunk_logits, &chunk_ms) ||
          chunk_logits == nullptr) {
        return false;
      }
      result->eval_time_ms += chunk_ms;
      if (!score_rows(*chunk_logits, pos, chunk_len)) {
        return false;
      }
      if (result->is_cancelled) {
        return true;
      }
      pos += chunk_len;
    }
    return true;
  }

  // Phase 1: Prefill tokens[0 .. eval_start_index] to obtain logits for position eval_start_index.
  const int32_t prefix_len = request.eval_start_index + 1;
  std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + prefix_len);
  double step_ms = 0.0;
  if (!hooks.prefill_prefix(prefix, &step_ms)) {
    return false;
  }
  result->eval_time_ms += step_ms;
  if (!score_rows(*hooks.logits_buffer, request.eval_start_index, 1)) {
    return false;
  }
  if (result->is_cancelled) {
    return true;
  }

  // Phase 2: Advance through remaining prediction positions [eval_start_index + 1 .. total - 2]
  // in chunks of up to max_verify_tokens for high throughput.
  for (int32_t pos = request.eval_start_index + 1; pos <= last_pred_pos;) {
    const int32_t remaining = last_pred_pos - pos + 1;
    if (remaining >= 2) {
      const int32_t chunk_len = std::min(hooks.max_verify_tokens, remaining);
      std::vector<int32_t> chunk(tokens.begin() + pos, tokens.begin() + pos + chunk_len);
      double verify_ms = 0.0;
      if (!hooks.verify_chunk(chunk, &verify_ms)) {
        return false;
      }
      result->eval_time_ms += verify_ms;
      if (!score_rows(*hooks.logits_buffer, pos, chunk_len)) {
        return false;
      }
      if (result->is_cancelled) {
        return true;
      }
      pos += chunk_len;
      if (pos <= last_pred_pos) {
        if (!hooks.commit_chunk(chunk_len, tokens[static_cast<size_t>(pos)])) {
          return false;
        }
      }
    } else {
      double decode_ms = 0.0;
      if (!hooks.decode_single(tokens[static_cast<size_t>(pos)], &decode_ms)) {
        return false;
      }
      result->eval_time_ms += decode_ms;
      if (!score_rows(*hooks.logits_buffer, pos, 1)) {
        return false;
      }
      ++pos;
    }
  }
  return true;
}

bool LogitsFileWriter::Open(const std::string &path, const int32_t vocabulary_size,
                            const std::vector<int32_t> &token_ids,
                            std::string *const error_message) {
  if (vocabulary_size <= 0) {
    SetErr(error_message, "invalid vocabulary size for logits file");
    return false;
  }
  stream_.open(path, std::ios::binary | std::ios::trunc);
  if (!stream_.good()) {
    SetErr(error_message, "failed to open logits output file: " + path);
    return false;
  }
  vocabulary_size_ = vocabulary_size;
  row_count_ = 0;
  fp16_scratch_.resize(static_cast<size_t>(vocabulary_size));
  stream_.write(kLogitsFileMagic, sizeof(kLogitsFileMagic));
  stream_.write(reinterpret_cast<const char *>(&kLogitsFileVersion), sizeof(kLogitsFileVersion));
  stream_.write(reinterpret_cast<const char *>(&vocabulary_size_), sizeof(vocabulary_size_));
  counts_offset_ = stream_.tellp();
  const int32_t placeholder_windows = 0;
  const int32_t placeholder_rows = 0;
  stream_.write(reinterpret_cast<const char *>(&placeholder_windows), sizeof(placeholder_windows));
  stream_.write(reinterpret_cast<const char *>(&placeholder_rows), sizeof(placeholder_rows));
  const int32_t token_count = static_cast<int32_t>(token_ids.size());
  stream_.write(reinterpret_cast<const char *>(&token_count), sizeof(token_count));
  if (token_count > 0) {
    stream_.write(reinterpret_cast<const char *>(token_ids.data()),
                  static_cast<std::streamsize>(token_count) * sizeof(int32_t));
  }
  if (!stream_.good()) {
    SetErr(error_message, "failed to write logits file header");
    return false;
  }
  return true;
}

bool LogitsFileWriter::WriteRow(const int32_t window_index, const int32_t position,
                                const int32_t target_token_id, const float *const logits,
                                const int32_t vocabulary_size, std::string *const error_message) {
  if (!stream_.is_open() || logits == nullptr || vocabulary_size != vocabulary_size_) {
    SetErr(error_message, "invalid state or dimensions in LogitsFileWriter::WriteRow");
    return false;
  }
  for (int32_t i = 0; i < vocabulary_size_; ++i) {
    fp16_scratch_[static_cast<size_t>(i)] = Float32ToFloat16Bits(logits[i]);
  }
  stream_.write(reinterpret_cast<const char *>(&window_index), sizeof(window_index));
  stream_.write(reinterpret_cast<const char *>(&position), sizeof(position));
  stream_.write(reinterpret_cast<const char *>(&target_token_id), sizeof(target_token_id));
  stream_.write(reinterpret_cast<const char *>(fp16_scratch_.data()),
                static_cast<std::streamsize>(vocabulary_size_) * sizeof(uint16_t));
  if (!stream_.good()) {
    SetErr(error_message, "failed to write logits row");
    return false;
  }
  ++row_count_;
  return true;
}

bool LogitsFileWriter::Close(const int32_t window_count, std::string *const error_message) {
  if (!stream_.is_open()) {
    return true;
  }
  stream_.seekp(counts_offset_);
  stream_.write(reinterpret_cast<const char *>(&window_count), sizeof(window_count));
  stream_.write(reinterpret_cast<const char *>(&row_count_), sizeof(row_count_));
  stream_.flush();
  const bool ok = stream_.good();
  stream_.close();
  if (!ok) {
    SetErr(error_message, "failed to finalize logits file header");
  }
  return ok;
}

bool LogitsFileReader::Open(const std::string &path, LogitsFileHeader *const header,
                            std::string *const error_message) {
  if (header == nullptr) {
    SetErr(error_message, "logits header output is null");
    return false;
  }
  stream_.open(path, std::ios::binary);
  if (!stream_.good()) {
    SetErr(error_message, "failed to open reference logits file: " + path);
    return false;
  }
  char magic[8] = {};
  uint32_t version = 0U;
  int32_t vocab = 0;
  int32_t windows = 0;
  int32_t rows = 0;
  int32_t token_count = 0;
  stream_.read(magic, sizeof(magic));
  stream_.read(reinterpret_cast<char *>(&version), sizeof(version));
  stream_.read(reinterpret_cast<char *>(&vocab), sizeof(vocab));
  stream_.read(reinterpret_cast<char *>(&windows), sizeof(windows));
  stream_.read(reinterpret_cast<char *>(&rows), sizeof(rows));
  stream_.read(reinterpret_cast<char *>(&token_count), sizeof(token_count));
  if (!stream_.good() || std::memcmp(magic, kLogitsFileMagic, sizeof(magic)) != 0 ||
      version != kLogitsFileVersion || vocab <= 0 || rows < 0 || token_count < 0) {
    SetErr(error_message, "invalid or corrupted reference logits file header: " + path);
    return false;
  }
  header->vocabulary_size = vocab;
  header->window_count = windows;
  header->row_count = rows;
  header->token_ids.resize(static_cast<size_t>(token_count));
  if (token_count > 0) {
    stream_.read(reinterpret_cast<char *>(header->token_ids.data()),
                 static_cast<std::streamsize>(token_count) * sizeof(int32_t));
    if (!stream_.good()) {
      SetErr(error_message, "failed to read token_ids from reference logits file");
      return false;
    }
  }
  vocabulary_size_ = vocab;
  total_rows_ = rows;
  rows_read_ = 0;
  fp16_scratch_.resize(static_cast<size_t>(vocab));
  return true;
}

bool LogitsFileReader::ReadNextRow(int32_t *const window_index, int32_t *const position,
                                   int32_t *const target_token_id,
                                   std::vector<float> *const logits,
                                   std::string *const error_message) {
  if (!stream_.is_open() || rows_read_ >= total_rows_ || window_index == nullptr ||
      position == nullptr || target_token_id == nullptr || logits == nullptr) {
    SetErr(error_message, "no more rows or invalid arguments in LogitsFileReader::ReadNextRow");
    return false;
  }
  stream_.read(reinterpret_cast<char *>(window_index), sizeof(*window_index));
  stream_.read(reinterpret_cast<char *>(position), sizeof(*position));
  stream_.read(reinterpret_cast<char *>(target_token_id), sizeof(*target_token_id));
  stream_.read(reinterpret_cast<char *>(fp16_scratch_.data()),
               static_cast<std::streamsize>(vocabulary_size_) * sizeof(uint16_t));
  if (!stream_.good()) {
    SetErr(error_message, "unexpected EOF while reading reference logits row");
    return false;
  }
  logits->resize(static_cast<size_t>(vocabulary_size_));
  for (int32_t i = 0; i < vocabulary_size_; ++i) {
    (*logits)[static_cast<size_t>(i)] = Float16BitsToFloat32(fp16_scratch_[static_cast<size_t>(i)]);
  }
  ++rows_read_;
  return true;
}

} // namespace inference
} // namespace omni_runtime

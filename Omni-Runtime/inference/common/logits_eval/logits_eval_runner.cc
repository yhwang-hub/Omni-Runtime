#include "Omni-Runtime/inference/common/logits_eval/logits_eval_runner.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>

#include "Omni-Runtime/inference/common/logits_eval/logits_eval.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace {

bool SetRunnerError(std::string *const error_message, const std::string &message) {
  if (error_message != nullptr) {
    *error_message = message;
  }
  return false;
}

} // namespace

bool LogitsEvalRunner::ReadFileToString(const std::string &path, std::string *const output) {
  OMNI_RETURN_VAL_IF(output == nullptr, false);
  std::ifstream stream(path, std::ios::binary);
  OMNI_RETURN_VAL_IF(!stream.good(), false);
  output->assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
  return !output->empty();
}

bool LogitsEvalRunner::BuildWindows(const int32_t total_tokens,
                                    const LogitsCorpusEvalConfig &config,
                                    std::vector<WindowSpec> *const windows) {
  OMNI_RETURN_VAL_IF(windows == nullptr || total_tokens < 2 || config.context_size_tokens < 2 ||
                         config.stride_tokens <= 0 ||
                         config.stride_tokens > config.context_size_tokens,
                     false);
  windows->clear();
  if (total_tokens <= config.context_size_tokens) {
    WindowSpec spec;
    spec.start_token = 0;
    spec.length_tokens = total_tokens;
    spec.eval_start_index =
        config.is_full_first_window ? 0 : std::max(0, std::min(total_tokens - 2, total_tokens / 2));
    windows->push_back(spec);
    return true;
  }
  for (int32_t start = 0; start + config.context_size_tokens <= total_tokens;
       start += config.stride_tokens) {
    WindowSpec spec;
    spec.start_token = start;
    spec.length_tokens = config.context_size_tokens;
    spec.eval_start_index =
        (start == 0 && config.is_full_first_window)
            ? 0
            : std::max(0, config.context_size_tokens - config.stride_tokens - 1);
    windows->push_back(spec);
    if (config.max_windows > 0 && static_cast<int32_t>(windows->size()) >= config.max_windows) {
      break;
    }
  }
  return !windows->empty();
}

double LogitsEvalRunner::ComputePercentile(std::vector<double> values, const double percentile) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double index = (percentile / 100.0) * static_cast<double>(values.size() - 1U);
  const size_t lo = static_cast<size_t>(std::floor(index));
  const size_t hi = static_cast<size_t>(std::ceil(index));
  const double fraction = index - static_cast<double>(lo);
  return values[lo] * (1.0 - fraction) + values[hi] * fraction;
}

bool LogitsEvalRunner::Run(InferenceEngine *const engine, const LogitsCorpusEvalConfig &config,
                           const LogitsWindowProgressCallback &progress_callback,
                           const std::function<bool()> &is_cancelled_callback,
                           LogitsCorpusEvalSummary *const summary,
                           std::string *const error_message) {
  OMNI_RETURN_VAL_IF(engine == nullptr || summary == nullptr,
                     SetRunnerError(error_message, "engine or summary output is null"));
  OMNI_RETURN_VAL_IF(config.text_file.empty() && config.kld_ref_path.empty(),
                     SetRunnerError(error_message, "text_file or kld_ref_path is required"));
  OMNI_RETURN_VAL_IF(config.context_size_tokens < 2 || config.stride_tokens <= 0 ||
                         config.stride_tokens > config.context_size_tokens,
                     SetRunnerError(error_message, "invalid context_size_tokens or stride_tokens"));

  *summary = LogitsCorpusEvalSummary{};
  summary->context_size_tokens = config.context_size_tokens;
  summary->stride_tokens = config.stride_tokens;

  std::vector<int32_t> all_tokens;
  int32_t vocabulary_size = 0;
  std::unique_ptr<LogitsFileReader> ref_reader;
  LogitsFileHeader ref_header;
  std::string io_error;

  if (!config.kld_ref_path.empty()) {
    ref_reader = std::make_unique<LogitsFileReader>();
    OMNI_RETURN_VAL_IF(!ref_reader->Open(config.kld_ref_path, &ref_header, &io_error),
                       SetRunnerError(error_message, io_error));
    all_tokens = ref_header.token_ids;
    vocabulary_size = ref_header.vocabulary_size;
  } else {
    std::string corpus;
    OMNI_RETURN_VAL_IF(!ReadFileToString(config.text_file, &corpus),
                       SetRunnerError(error_message, "failed to read corpus: " + config.text_file));
    LogitsEvalRequest tok_req;
    tok_req.text = std::move(corpus);
    tok_req.is_tokenize_only = true;
    LogitsEvalResult tok_res;
    OMNI_RETURN_VAL_IF(!engine->EvaluateLogits(tok_req, &tok_res),
                       SetRunnerError(error_message, engine->error_message()));
    all_tokens = std::move(tok_res.token_ids);
    vocabulary_size = tok_res.vocabulary_size;
  }

  std::vector<WindowSpec> windows;
  OMNI_RETURN_VAL_IF(!BuildWindows(static_cast<int32_t>(all_tokens.size()), config, &windows),
                     SetRunnerError(error_message, "corpus has insufficient tokens for windowing"));

  const int32_t needed_tokens = windows.back().start_token + windows.back().length_tokens;
  const int32_t saved_token_count =
      std::min<int32_t>(needed_tokens, static_cast<int32_t>(all_tokens.size()));
  std::vector<int32_t> eval_tokens(all_tokens.begin(), all_tokens.begin() + saved_token_count);

  std::unique_ptr<LogitsFileWriter> writer;
  if (!config.dump_logits_path.empty()) {
    writer = std::make_unique<LogitsFileWriter>();
    OMNI_RETURN_VAL_IF(!writer->Open(config.dump_logits_path, vocabulary_size, eval_tokens,
                                     &io_error),
                       SetRunnerError(error_message, io_error));
  }

  std::vector<LogitsBucketStats> buckets;
  if (config.bucket_size_tokens > 0) {
    const int32_t bucket_count =
        (config.context_size_tokens + config.bucket_size_tokens - 1) / config.bucket_size_tokens;
    buckets.resize(static_cast<size_t>(bucket_count));
    for (int32_t b = 0; b < bucket_count; ++b) {
      buckets[static_cast<size_t>(b)].start_position = b * config.bucket_size_tokens;
      buckets[static_cast<size_t>(b)].end_position =
          std::min(config.context_size_tokens, (b + 1) * config.bucket_size_tokens);
    }
  }

  double total_nll = 0.0;
  double total_nll_sq = 0.0;
  double total_eval_ms = 0.0;
  int32_t total_scored = 0;
  int32_t total_top1_hits = 0;

  std::vector<double> kld_values;
  double total_ref_nll = 0.0;
  double total_kld_nats = 0.0;
  double max_abs_diff = 0.0;
  int32_t kld_rows = 0;
  int32_t top1_matches = 0;
  int32_t top5_matches = 0;
  bool is_callback_failed = false;
  std::string callback_error;
  std::vector<float> ref_row_logits;

  const int32_t total_windows = static_cast<int32_t>(windows.size());
  for (int32_t wi = 0; wi < total_windows; ++wi) {
    if (is_cancelled_callback && is_cancelled_callback()) {
      summary->is_cancelled = true;
      break;
    }
    const WindowSpec &window = windows[static_cast<size_t>(wi)];
    LogitsEvalRequest req;
    req.token_ids.assign(all_tokens.begin() + window.start_token,
                         all_tokens.begin() + window.start_token + window.length_tokens);
    req.eval_start_index = window.eval_start_index;
    req.logits_callback = [&](const int32_t pos, const int32_t target_id,
                              const float *const logits, const int32_t v_size) -> bool {
      if (is_cancelled_callback && is_cancelled_callback()) {
        return false;
      }
      if (writer != nullptr) {
        if (!writer->WriteRow(wi, pos, target_id, logits, v_size, &callback_error)) {
          is_callback_failed = true;
          return false;
        }
      }
      if (ref_reader != nullptr) {
        int32_t ref_win = -1;
        int32_t ref_pos = -1;
        int32_t ref_target = -1;
        if (!ref_reader->ReadNextRow(&ref_win, &ref_pos, &ref_target, &ref_row_logits,
                                     &callback_error)) {
          is_callback_failed = true;
          return false;
        }
        if (ref_win != wi || ref_pos != pos || ref_target != target_id ||
            static_cast<int32_t>(ref_row_logits.size()) != v_size) {
          callback_error = "reference logits alignment mismatch at window=" + std::to_string(wi) +
                           " pos=" + std::to_string(pos);
          is_callback_failed = true;
          return false;
        }
        LogitsRowComparison cmp;
        if (!CompareLogitsRows(ref_row_logits.data(), logits, v_size, target_id, &cmp)) {
          callback_error = "failed to compute KLD comparison";
          is_callback_failed = true;
          return false;
        }
        kld_values.push_back(cmp.kl_divergence_nats);
        total_ref_nll += cmp.ref_nll;
        total_kld_nats += cmp.kl_divergence_nats;
        max_abs_diff = std::max(max_abs_diff, cmp.max_abs_diff);
        if (cmp.is_top1_match) {
          ++top1_matches;
        }
        if (cmp.is_top5_match) {
          ++top5_matches;
        }
        ++kld_rows;
      }
      double row_nll = 0.0;
      int32_t row_argmax = -1;
      if (ScoreLogitsRow(logits, v_size, target_id, &row_nll, &row_argmax)) {
        total_nll_sq += row_nll * row_nll;
        if (!buckets.empty() && config.bucket_size_tokens > 0) {
          const int32_t b_idx =
              std::min<int32_t>(static_cast<int32_t>(buckets.size()) - 1,
                                pos / config.bucket_size_tokens);
          LogitsBucketStats &bucket = buckets[static_cast<size_t>(b_idx)];
          bucket.total_nll += row_nll;
          ++bucket.scored_token_count;
          if (row_argmax == target_id) {
            ++bucket.top1_hit_count;
          }
        }
      }
      return true;
    };

    LogitsEvalResult res;
    OMNI_RETURN_VAL_IF(
        !engine->EvaluateLogits(req, &res) || is_callback_failed,
        SetRunnerError(error_message,
                       is_callback_failed ? callback_error : engine->error_message()));
    total_nll += res.total_nll;
    total_scored += res.evaluated_token_count;
    total_top1_hits += res.top1_hit_count;
    total_eval_ms += res.eval_time_ms;
    summary->window_count = wi + 1;

    if (res.is_cancelled) {
      summary->is_cancelled = true;
      break;
    }
    if (progress_callback) {
      LogitsWindowProgress prog;
      prog.window_index = wi + 1;
      prog.total_windows = total_windows;
      prog.scored_token_count = res.evaluated_token_count;
      prog.window_perplexity = res.perplexity();
      prog.running_perplexity = std::exp(total_nll / std::max(1, total_scored));
      prog.window_top1_accuracy = res.top1_accuracy();
      prog.eval_time_ms = res.eval_time_ms;
      prog.has_kld = kld_rows > 0;
      if (prog.has_kld) {
        prog.running_kld_nats = total_kld_nats / kld_rows;
        prog.running_top1_agreement = static_cast<double>(top1_matches) / kld_rows;
      }
      progress_callback(prog);
    }
  }

  if (writer != nullptr) {
    OMNI_RETURN_VAL_IF(!writer->Close(summary->window_count, &io_error),
                       SetRunnerError(error_message, io_error));
  }

  summary->vocabulary_size = vocabulary_size;
  summary->scored_token_count = total_scored;
  summary->top1_hit_count = total_top1_hits;
  summary->eval_time_ms = total_eval_ms;
  summary->mean_nll = total_scored > 0 ? total_nll / total_scored : 0.0;
  summary->perplexity = total_scored > 0 ? std::exp(summary->mean_nll) : 0.0;
  const double nll_var =
      total_scored > 1
          ? std::max(0.0, (total_nll_sq / total_scored) - summary->mean_nll * summary->mean_nll)
          : 0.0;
  summary->nll_se = total_scored > 1 ? std::sqrt(nll_var / (total_scored - 1)) : 0.0;
  summary->perplexity_se = summary->perplexity * summary->nll_se;
  summary->top1_accuracy =
      total_scored > 0 ? static_cast<double>(total_top1_hits) / total_scored : 0.0;
  summary->scored_tok_per_sec =
      total_eval_ms > 0.0 ? 1000.0 * static_cast<double>(total_scored) / total_eval_ms : 0.0;
  for (const LogitsBucketStats &b : buckets) {
    if (b.scored_token_count > 0) {
      summary->position_buckets.push_back(b);
    }
  }
  if (kld_rows > 0) {
    summary->has_kld = true;
    summary->kld_row_count = kld_rows;
    summary->top1_match_count = top1_matches;
    summary->top5_match_count = top5_matches;
    summary->ref_perplexity = std::exp(total_ref_nll / kld_rows);
    summary->delta_ppl_pct = summary->ref_perplexity > 0.0
                                 ? 100.0 * (summary->perplexity - summary->ref_perplexity) /
                                       summary->ref_perplexity
                                 : 0.0;
    summary->mean_kld_nats = total_kld_nats / kld_rows;
    summary->kld_p50_nats = ComputePercentile(kld_values, 50.0);
    summary->kld_p95_nats = ComputePercentile(kld_values, 95.0);
    summary->kld_p99_nats = ComputePercentile(kld_values, 99.0);
    summary->top1_agreement = static_cast<double>(top1_matches) / kld_rows;
    summary->top5_agreement = static_cast<double>(top5_matches) / kld_rows;
    summary->max_abs_logit_diff = max_abs_diff;
  }
  return true;
}

} // namespace inference
} // namespace omni_runtime

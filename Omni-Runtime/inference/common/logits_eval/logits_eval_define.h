#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/memory/buffer.h"

namespace omni_runtime {
namespace inference {

struct LogitsRowComparison final {
  double kl_divergence_nats = 0.0;
  double ref_nll = 0.0;
  double cand_nll = 0.0;
  double delta_nll = 0.0;
  double max_abs_diff = 0.0;
  int32_t ref_top1 = -1;
  int32_t cand_top1 = -1;
  bool is_top1_match = false;
  bool is_top5_match = false;
};

struct LogitsEvalHooks final {
  std::function<bool(const std::vector<int32_t> &prefix_tokens, double *const elapsed_ms)>
      prefill_prefix;
  std::function<bool(const std::vector<int32_t> &chunk_tokens, double *const elapsed_ms)>
      verify_chunk;
  std::function<bool(const int32_t chunk_len, const int32_t next_token)> commit_chunk;
  std::function<bool(const int32_t input_token, double *const elapsed_ms)> decode_single;
  // Optional fast batched prefill-logits hook: advances state by chunk_tokens starting at
  // start_pos and writes [chunk_tokens.size(), vocabulary_size] logits into *logits_out.
  std::function<bool(const std::vector<int32_t> &chunk_tokens, const int32_t start_pos,
                     const memory::Buffer **logits_out, double *const elapsed_ms)>
      eval_logits_chunk;
  const memory::Buffer *logits_buffer = nullptr;
  backend::ScalarType scalar_type = backend::ScalarType::kFloat32;
  int32_t vocabulary_size = 0;
  int32_t max_verify_tokens = 8;
  int32_t max_eval_chunk_tokens = 0;
  std::string backend_name;
};

struct LogitsFileHeader final {
  int32_t vocabulary_size = 0;
  int32_t window_count = 0;
  int32_t row_count = 0;
  std::vector<int32_t> token_ids;
};

struct LogitsBucketStats final {
  int32_t start_position = 0;
  int32_t end_position = 0;
  int32_t scored_token_count = 0;
  double total_nll = 0.0;
  int32_t top1_hit_count = 0;

  double perplexity() const {
    return scored_token_count > 0 ? std::exp(total_nll / scored_token_count) : 0.0;
  }

  double top1_accuracy() const {
    return scored_token_count > 0
               ? static_cast<double>(top1_hit_count) / scored_token_count
               : 0.0;
  }
};

struct LogitsCorpusEvalConfig final {
  std::string text_file;
  std::string dump_logits_path;
  std::string kld_ref_path;
  int32_t context_size_tokens = 512;
  int32_t stride_tokens = 256;
  int32_t max_windows = 0;
  int32_t bucket_size_tokens = 0;
  bool is_full_first_window = false;
};

struct LogitsWindowProgress final {
  int32_t window_index = 0;
  int32_t total_windows = 0;
  int32_t scored_token_count = 0;
  double window_perplexity = 0.0;
  double running_perplexity = 0.0;
  double window_top1_accuracy = 0.0;
  double eval_time_ms = 0.0;
  bool has_kld = false;
  double running_kld_nats = 0.0;
  double running_top1_agreement = 0.0;
};

struct LogitsCorpusEvalSummary final {
  int32_t vocabulary_size = 0;
  int32_t window_count = 0;
  int32_t context_size_tokens = 0;
  int32_t stride_tokens = 0;
  int32_t scored_token_count = 0;
  int32_t top1_hit_count = 0;
  double mean_nll = 0.0;
  double nll_se = 0.0;
  double perplexity = 0.0;
  double perplexity_se = 0.0;
  double top1_accuracy = 0.0;
  double eval_time_ms = 0.0;
  double scored_tok_per_sec = 0.0;
  bool has_kld = false;
  int32_t kld_row_count = 0;
  int32_t top1_match_count = 0;
  int32_t top5_match_count = 0;
  double ref_perplexity = 0.0;
  double delta_ppl_pct = 0.0;
  double mean_kld_nats = 0.0;
  double kld_p50_nats = 0.0;
  double kld_p95_nats = 0.0;
  double kld_p99_nats = 0.0;
  double top1_agreement = 0.0;
  double top5_agreement = 0.0;
  double max_abs_logit_diff = 0.0;
  bool is_cancelled = false;
  std::vector<LogitsBucketStats> position_buckets;
};

using LogitsWindowProgressCallback = std::function<void(const LogitsWindowProgress &)>;

} // namespace inference
} // namespace omni_runtime

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace omni_runtime {
namespace inference {

// Receives complete UTF-8 text increments; false cancels generation successfully.
using TextStreamCallback = std::function<bool(const std::string &)>;

// Receives FP32 logits for one prediction step (predicting token_ids[position + 1] from
// token_ids[0..position]); returning false cancels evaluation cleanly.
using LogitsStepCallback = std::function<bool(const int32_t position, const int32_t target_token_id,
                                              const float *const logits, const int32_t vocab_size)>;

enum class ModelBackend : uint8_t {
  kAuto = 0,
  kCpu = 1,
  kGpu = 2,
};

enum class ModelWeightType : uint8_t {
  kAuto = 0,
  kFloat32 = 1,
  kFloat16 = 2,
  kBFloat16 = 3,
  kInt8 = 4,
};

struct ChatMessage final {
  std::string role;
  std::string content;
  bool has_image = false;
};

struct GenerationRequest final {
  std::string prompt;
  std::vector<ChatMessage> messages;
  // Optional partial assistant prefix appended right after the assistant turn header.
  std::string assistant_prefill;
  std::string image_path;
  int32_t max_new_tokens = 0;
  // Maximum tokens permitted inside <think>...</think> before early-stopping for convergence (0 = unlimited).
  int32_t thinking_budget_tokens = 0;
  // Request-level sampling controls. When temperature <= 0 and presence_penalty <= 0,
  // executors take the zero-overhead GPU argmax + speculative decoding path.
  float temperature = 0.0F;
  float top_p = 1.0F;
  int32_t top_k = 0;
  float presence_penalty = 0.0F;
  uint64_t seed = 0U;
  bool enable_thinking = true;
  bool is_speculative_enabled = true;
  bool enable_prefix_cache = true;
  bool auto_clamp_max_new_tokens = false;
  std::vector<std::string> stop_sequences;
  TextStreamCallback stream_callback;

  bool IsStochasticSampling() const {
    return temperature > 0.0F || presence_penalty > 0.0F;
  }
};

struct ImageSize final {
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
};

struct GenerationResult final {
  std::vector<int32_t> prompt_token_ids;
  std::vector<int32_t> generated_token_ids;
  std::string text;
  std::string backend_name;
  ImageSize input_image_size;
  ImageSize resized_image_size;
  int32_t prefill_token_count = 0;
  int32_t cached_prefix_token_count = 0;
  int32_t vision_token_count = 0;
  int32_t decode_token_count = 0;
  int32_t speculative_draft_count = 0;
  int32_t speculative_accepted_count = 0;
  int32_t speculative_step_count = 0;
  double prefill_time_ms = 0.0;
  double vision_time_ms = 0.0;
  double decode_time_ms = 0.0;
  double draft_time_ms = 0.0;
  size_t gpu_memory_bytes = 0U;
  bool is_vision_cache_hit = false;
  bool is_truncated_by_length = false;
  bool is_thinking_budget_reached = false;
  bool is_cancelled = false;

  double prefill_tokens_per_second() const {
    return prefill_time_ms > 0.0 ? 1000.0 * prefill_token_count / prefill_time_ms : 0.0;
  }

  double decode_tokens_per_second() const {
    return decode_time_ms > 0.0 ? 1000.0 * decode_token_count / decode_time_ms : 0.0;
  }

  double speculative_accept_rate() const {
    return speculative_draft_count > 0
               ? static_cast<double>(speculative_accepted_count) / speculative_draft_count
               : 0.0;
  }

  double average_tokens_per_step() const {
    return speculative_step_count > 0
               ? static_cast<double>(decode_token_count) / speculative_step_count
               : 1.0;
  }
};

struct LogitsEvalRequest final {
  // Either raw text (encoded with the model tokenizer) or explicit token_ids must be provided.
  std::string text;
  std::vector<int32_t> token_ids;
  // When true, only tokenizes text into result->token_ids without executing forward passes.
  bool is_tokenize_only = false;
  // First prediction position i (0 <= i < token_ids.size() - 1) to score.
  // Prefix tokens [0..eval_start_index] are prefilled in bulk; positions
  // [eval_start_index..token_ids.size() - 2] are scored sequentially.
  int32_t eval_start_index = 0;
  // Optional streaming callback receiving FP32 logits for each scored position.
  LogitsStepCallback logits_callback;
};

struct LogitsEvalResult final {
  std::vector<int32_t> token_ids;
  int32_t vocabulary_size = 0;
  int32_t evaluated_token_count = 0;
  double total_nll = 0.0;
  int32_t top1_hit_count = 0;
  double eval_time_ms = 0.0;
  std::string backend_name;
  bool is_cancelled = false;

  double mean_nll() const {
    return evaluated_token_count > 0 ? total_nll / evaluated_token_count : 0.0;
  }

  double perplexity() const {
    return evaluated_token_count > 0 ? std::exp(mean_nll()) : 0.0;
  }

  double top1_accuracy() const {
    return evaluated_token_count > 0
               ? static_cast<double>(top1_hit_count) / evaluated_token_count
               : 0.0;
  }
};

const char *ModelBackendName(const ModelBackend backend);
const char *ModelWeightTypeName(const ModelWeightType weight_type);

} // namespace inference
} // namespace omni_runtime

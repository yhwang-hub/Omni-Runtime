#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/models/components/qwen_multimodal/processor_define.h"
#include "Omni-Runtime/models/components/qwen_vision/config_define.h"

namespace omni_runtime {
namespace inference {
namespace qwen4 {

enum class ExpertQuantization : int32_t {
  kNvfp4 = 0,
  kFp8Block128 = 1,
};

struct Qwen4Config final : public qwen3::LanguageConfig {
  ExpertQuantization expert_quantization = ExpertQuantization::kNvfp4;
  int32_t rotary_size = 0;
  int32_t convolution_size = 0;
  int32_t recurrent_head_size = 0;
  int32_t recurrent_key_heads = 0;
  int32_t recurrent_value_heads = 0;
  int32_t full_attention_interval = 0;
  int32_t expert_count = 0;
  int32_t expert_used_count = 0;
  int32_t expert_feed_forward_size = 0;
  int32_t shared_expert_feed_forward_size = 0;
  int32_t hc_count = 0;
  int32_t hc_lowrank = 0;
  int32_t qsa_indexer_n_heads = 0;
  int32_t qsa_indexer_kv_heads = 0;
  int32_t qsa_indexer_head_dim = 0;
  int32_t qsa_indexer_budget = 0;
  int32_t qsa_indexer_compress_ratio = 0;
  int32_t ple_embed_dim = 0;
  int32_t ple_ngram_size = 0;
  int32_t ple_heads_per_ngram = 0;
  int32_t ple_conv_kernel = 0;
  uint64_t ple_vocab_size = 0U;
  int32_t end_of_sequence_id = -1;
  int32_t end_of_text_id = -1;
  int32_t image_id = -1;
  std::vector<bool> recurrent_layers;
  std::vector<int32_t> ple_layer_ids;
  qwen3::Qwen3VisionConfig vision;

  bool IsRecurrent(const int32_t layer) const {
    return layer >= 0 && static_cast<size_t>(layer) < recurrent_layers.size() &&
           recurrent_layers[layer];
  }

  bool HasPle(const int32_t layer) const {
    return std::find(ple_layer_ids.begin(), ple_layer_ids.end(), layer) != ple_layer_ids.end();
  }

  int32_t hc_hidden_size() const {
    return hc_count * hidden_size;
  }

  int32_t ple_total_heads() const {
    return (ple_ngram_size - 1) * ple_heads_per_ngram;
  }

  int32_t ple_head_dim() const {
    const int32_t heads = ple_total_heads();
    return heads > 0 ? ple_embed_dim / heads : 0;
  }
};

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime

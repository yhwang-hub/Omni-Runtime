#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "Omni-Runtime/backend/backend.h"
#include "Omni-Runtime/inference/model_loader/weight_define.h"
#include "Omni-Runtime/memory/buffer.h"

namespace omni_runtime {
namespace inference {
namespace qwen3_5 {

class DSpineModel final {
public:
  struct Config final {
    int32_t layer_count = 0;
    int32_t hidden_size = 0;
    int32_t feed_forward_size = 0;
    int32_t query_head_count = 0;
    int32_t kv_head_count = 0;
    int32_t head_dim = 0;
    int32_t sliding_window = 0;
    int32_t vocabulary_size = 0;
    int32_t target_layer_count = 0;
    int32_t block_size = 0;
    int32_t mask_token_id = 0;
    int32_t code_size = 0;
    int32_t rank = 0;
    int32_t head_topk = 16;
    float rope_theta = 10000000.0F;
    float rms_norm_epsilon = 1e-6F;
    float bridge_epsilon = 1e-6F;
    std::vector<int32_t> target_layer_ids;
  };

  bool Load(const std::string &gguf_path, const int32_t expected_hidden_size,
            const int32_t expected_vocab_size, const int32_t expected_target_layers,
            const WeightStorage &target_head_weight, const bool is_target_head_soa,
            const std::shared_ptr<backend::Backend> &backend, size_t *const gpu_memory_bytes);

  bool IsLoaded() const {
    return is_loaded_;
  }

  const Config &config() const {
    return config_;
  }

  const std::unordered_map<std::string, memory::BufferPtr> &weights() const {
    return weights_;
  }

  const memory::BufferPtr &tg_table() const {
    return tg_table_;
  }

  const std::string &error_message() const {
    return error_message_;
  }

  int32_t FindTapIndex(const int32_t target_layer) const;

private:
  bool SetError(const std::string &message);

  Config config_;
  std::unordered_map<std::string, memory::BufferPtr> weights_;
  memory::BufferPtr tg_table_;
  bool is_loaded_ = false;
  std::string error_message_;
};

class DSpineDrafter final {
public:
  struct StateSnapshot final {
    int32_t ring_position = 0;
    std::vector<memory::BufferPtr> key_caches;
    std::vector<memory::BufferPtr> value_caches;
  };

  explicit DSpineDrafter(const DSpineModel &model);

  bool Init(const std::shared_ptr<backend::Backend> &backend,
            const WeightStorage &target_embed_weight, const WeightStorage &target_head_weight,
            const bool is_target_head_soa, const int32_t block_size,
            size_t *const gpu_memory_bytes);
  bool Reset();
  bool SaveState(StateSnapshot *const snapshot) const;
  bool RestoreState(const StateSnapshot &snapshot);
  bool AdvanceRingPositionOnly(const int32_t token_count);
  bool AppendContext(const backend::DeviceView &tapped_hidden, const int32_t token_count);
  bool Propose(const int32_t anchor_token, const int32_t max_draft_tokens,
               std::vector<int32_t> *const draft_tokens, double *const elapsed_ms);

  int32_t block_size() const {
    return block_size_;
  }

  int32_t sliding_window() const {
    return model_.config().sliding_window;
  }

  int32_t tap_concat_dim() const {
    return static_cast<int32_t>(model_.config().target_layer_ids.size()) *
           model_.config().hidden_size;
  }

  const std::string &error_message() const {
    return error_message_;
  }

private:
  static constexpr int32_t kContextChunkTokens = 512;
  static constexpr int32_t kMaxAppendGraphTokens = 8;

  struct LayerRing final {
    memory::BufferPtr key_cache;
    memory::BufferPtr value_cache;
  };

  bool Allocate(const std::string &name, const size_t bytes, size_t *const gpu_memory_bytes);
  bool PrepareAppendPlan(const backend::DeviceView &tapped_hidden, const int32_t count);
  bool PrepareDraftPlan(const WeightStorage &target_embed_weight,
                        const WeightStorage &target_head_weight, const bool is_target_head_soa);
  backend::DeviceView WeightView(const std::string &name) const;
  backend::DeviceView BufferView(const std::string &name) const;
  bool SetError(const std::string &message);

  const DSpineModel &model_;
  std::shared_ptr<backend::Backend> backend_;
  int32_t block_size_ = 0;
  int32_t ring_position_host_ = 0;
  std::vector<LayerRing> rings_;
  std::unordered_map<std::string, memory::BufferPtr> buffers_;
  std::unique_ptr<backend::ExecutionPlan> draft_plan_;
  backend::DeviceView append_tapped_view_;
  std::array<std::unique_ptr<backend::ExecutionPlan>, kMaxAppendGraphTokens + 1> append_plans_;
  std::string error_message_;
};

} // namespace qwen3_5
} // namespace inference
} // namespace omni_runtime

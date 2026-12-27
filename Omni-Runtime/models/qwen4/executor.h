#pragma once

#include <array>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "Omni-Runtime/backend/backend.h"
#include "Omni-Runtime/inference/executor/model_executor.h"
#include "Omni-Runtime/inference/inference_graph/operator_graph.h"
#include "Omni-Runtime/inference/sampling/sampler.h"
#include "Omni-Runtime/memory/buffer.h"
#include "Omni-Runtime/models/components/qwen_multimodal/processor_define.h"
#include "Omni-Runtime/models/qwen4/dflash2_drafter.h"

namespace omni_runtime {
namespace inference {
namespace qwen4 {

class Qwen4Model;

class Qwen4Executor final : public ModelExecutor {
public:
  explicit Qwen4Executor(const Qwen4Model &model);
  bool Init() override;
  bool Execute(const ModelRequest &request, ModelResult *const result) override;

private:
  static constexpr int32_t kPrefillBatchTokens = 512;
  static constexpr int32_t kMaxVerifyTokens = 8;
  static constexpr size_t kMaxPrefixCheckpoints = 6U;
  static constexpr size_t kMaxVisionPlanCacheEntries = 24U;
  static constexpr size_t kMaxVisionSeenKeys = 64U;
  static constexpr int32_t kDefaultMaxVisionMergedTokens = 3072;

  struct LayerState final {
    memory::BufferPtr key;
    memory::BufferPtr value;
    memory::BufferPtr qsa_pending_keys;
    memory::BufferPtr qsa_pending_positions;
    memory::BufferPtr qsa_compressed_k;
    memory::BufferPtr verify_qsa_qk;
    memory::BufferPtr convolution;
    memory::BufferPtr recurrent;
    memory::BufferPtr verify_qkv;
    memory::BufferPtr verify_alpha;
    memory::BufferPtr verify_beta;
    memory::BufferPtr ple_conv_state;
    memory::BufferPtr verify_ple_conv_in;
  };

  struct PrefixCheckpoint final {
    std::vector<int32_t> tokens;
    std::string image_path;
    int32_t next_rope_position = 0;
    std::vector<int32_t> ple_history;
    memory::BufferPtr recurrent_state_snapshot;
    DFlash2Drafter::StateSnapshot dflash2_snapshot;
    bool has_dflash2 = false;
  };

  struct RequestState final {
    memory::BufferPtr recurrent_state_arena;
    memory::BufferPtr backup_recurrent_state_arena;
    std::vector<LayerState> layers;
    int32_t used_token_count = 0;
    int32_t next_rope_position = 0;
    int32_t last_verify_count = 0;
    int32_t pending_token_id = -1;
    std::vector<int32_t> cached_tokens;
    std::vector<int32_t> pending_verify_tokens;
    std::vector<int32_t> ple_history_host;
    std::string cached_image_path;
    int32_t cached_image_tokens = 0;
    int32_t cached_image_grid_height = 0;
    int32_t cached_image_grid_width = 0;
    ImageSize cached_input_image_size;
    ImageSize cached_resized_image_size;
    std::vector<PrefixCheckpoint> checkpoints;
    bool is_stochastic_sampling = false;
    SamplingConfig sampling_config;
    std::vector<uint8_t> present_tokens_host;
  };

  struct VisionPlanKey final {
    int32_t input_width_pixels = 0;
    int32_t input_height_pixels = 0;
    int32_t grid_height = 0;
    int32_t grid_width = 0;

    bool operator==(const VisionPlanKey &other) const {
      return input_width_pixels == other.input_width_pixels &&
             input_height_pixels == other.input_height_pixels &&
             grid_height == other.grid_height && grid_width == other.grid_width;
    }
  };

  struct VisionPlanEntry final {
    VisionPlanKey key;
    std::unique_ptr<backend::ExecutionPlan> plan;
  };

  struct ExecutionContext final {
    std::shared_ptr<backend::Backend> backend;
    std::unique_ptr<backend::EventTimer> timer;
    std::unordered_map<std::string, memory::BufferPtr> buffers;
    size_t gpu_memory_bytes = 0U;
    std::unique_ptr<backend::ExecutionPlan> decode_plan;
    std::unique_ptr<backend::ExecutionPlan> prefill_plan_512;
    std::vector<backend::ComputeNode> prefill_embedding_512;
    std::array<std::unique_ptr<backend::ExecutionPlan>, kMaxVerifyTokens + 1> verify_plans;
    std::array<std::unique_ptr<backend::ExecutionPlan>, kMaxVerifyTokens> replay_plans;
    std::vector<VisionPlanEntry> vision_plan_cache;
    std::vector<VisionPlanKey> vision_seen_keys;
    std::unique_ptr<DFlash2Drafter> dflash2;
  };

  bool RunDecodeStep(int32_t *const token, double *const elapsed_ms);
  bool PrepareGpuSampling(const SamplingConfig &sampling_config, const uint64_t seed);
  bool MarkPresentTokenOnGpu(const int32_t token_id);
  bool SampleTokensOnGpu(const int32_t rows, const int32_t *const draft_tokens,
                         int32_t *const sampled_tokens);
  bool SamplePendingTokenFromLogits(const SamplingConfig &sampling_config,
                                    std::vector<uint8_t> *const present_tokens,
                                    std::vector<float> *const logits_host,
                                    std::mt19937_64 *const rng, int32_t *const token);
  bool EvaluateLogits(const LogitsEvalRequest &request, LogitsEvalResult *const output);
  bool RunVerifyStep(const std::vector<int32_t> &input_tokens,
                     std::vector<int32_t> *const predictions, double *const elapsed_ms);
  bool CommitVerifyStep(const int32_t accepted_step_count, const int32_t next_token);
  bool AdvancePleHistory(const int32_t *const consumed_tokens, const int32_t count);
  bool SavePrefixCheckpoint(const std::vector<int32_t> &tokens, const std::string &image_path,
                            const int32_t next_rope_position);
  bool RestorePrefixCheckpoint(const PrefixCheckpoint &checkpoint);
  bool PrepareVerifyPlan(const int32_t token_count);
  bool PrepareReplayPlan(const int32_t step_count);
  bool BackupRecurrentStates();
  bool ReplayRecurrentStates(const int32_t step_count);
  bool Allocate(const std::string &name, const size_t bytes);
  bool AllocateStorage();
  bool ResetState();
  bool EncodeImage(const GenerationRequest &request, qwen3::Prompt *const prompt,
                   GenerationResult *const result);
  bool Prefill(const GenerationRequest &request, const qwen3::Prompt &prompt,
               int32_t *const next_token, GenerationResult *const result);
  bool MakeLanguageNodes(const int32_t tokens, const int32_t start, const bool is_decode,
                         const bool is_verify, std::vector<backend::ComputeNode> *const embedding,
                         std::vector<backend::ComputeNode> *const nodes);
  bool PrepareDecode();
  bool BindLayer(const int32_t layer, const bool is_verify,
                 OperatorGraphBindings *const bindings) const;
  OperatorGraphBindings Bindings() const;
  backend::DeviceView View(const std::string &name) const;
  backend::ScalarType ComputeType() const;

  const Qwen4Model &model_;
  OperatorGraphConfig graph_config_;
  RequestState state_;
  ExecutionContext context_;
};

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "Omni-Runtime/backend/backend.h"
#include "Omni-Runtime/inference/executor/model_executor.h"
#include "Omni-Runtime/inference/inference_graph/operator_graph.h"
#include "Omni-Runtime/memory/buffer.h"
#include "Omni-Runtime/models/pi05/config_define.h"
#include "Omni-Runtime/models/pi05/model.h"
#include "Omni-Runtime/models/pi05/processor.h"

namespace omni_runtime {
namespace inference {
namespace pi05 {

class Pi05Executor final : public ModelExecutor {
public:
  explicit Pi05Executor(const Pi05Model &model);
  ~Pi05Executor() override;

  bool Init() override;
  bool Execute(const ModelRequest &request, ModelResult *const result) override;

  bool PredictAction(const Pi05ActionRequest &request, Pi05ActionResult *const result);

private:
  static constexpr int32_t kMaxSupportedCameras = 4;
  static constexpr size_t kMaxCachedPrefixPlans = 16U;

  struct VisionWorkspaces final {
    memory::BufferPtr source;
    memory::BufferPtr patches;
    memory::BufferPtr patch_embedding;
    memory::BufferPtr hidden;
    memory::BufferPtr residual;
    memory::BufferPtr normalized;
    memory::BufferPtr query;
    memory::BufferPtr key;
    memory::BufferPtr value;
    memory::BufferPtr attention;
    memory::BufferPtr projected;
    memory::BufferPtr feed_forward;
    memory::BufferPtr embedding;
  };

  struct VlmWorkspaces final {
    memory::BufferPtr text_tokens;
    memory::BufferPtr positions;
    memory::BufferPtr hidden;
    memory::BufferPtr normalized;
    memory::BufferPtr query;
    memory::BufferPtr key;
    memory::BufferPtr query_rotated;
    memory::BufferPtr key_rotated;
    memory::BufferPtr value;
    memory::BufferPtr attention;
    memory::BufferPtr projected;
    memory::BufferPtr ffn_gate;
    memory::BufferPtr ffn_up;
  };

  struct ExpertWorkspaces final {
    memory::BufferPtr action;
    memory::BufferPtr hidden;
    memory::BufferPtr normalized;
    memory::BufferPtr query;
    memory::BufferPtr key;
    memory::BufferPtr query_rotated;
    memory::BufferPtr key_rotated;
    memory::BufferPtr value;
    memory::BufferPtr positions;
    memory::BufferPtr cache_position;
    memory::BufferPtr attention;
    memory::BufferPtr projected;
    memory::BufferPtr ffn_gate;
    memory::BufferPtr ffn_up;
    memory::BufferPtr velocity;
  };

  struct SharedKvState final {
    int32_t cache_capacity = 0;
    std::vector<memory::BufferPtr> key_caches;
    std::vector<memory::BufferPtr> value_caches;
  };

  struct ExecutionContext final {
    VisionWorkspaces vision_ws;
    VlmWorkspaces vlm_ws;
    ExpertWorkspaces expert_ws;
    SharedKvState kv_state;
    memory::BufferPtr sync_sentinel;
    // Cached resident CUDA Graphs (destroyed before workspaces/KV state).
    std::unordered_map<int32_t, std::unique_ptr<backend::ExecutionPlan>> vision_plans;
    std::unordered_map<int32_t, std::unique_ptr<backend::ExecutionPlan>> prefix_plans;
    std::unordered_map<int32_t, Pi05Model::AdaRmsDeviceTable> custom_adarms_tables;
    std::unordered_map<int32_t, std::unique_ptr<backend::ExecutionPlan>> expert_plans;
  };

  size_t RuntimeElementSize() const;
  backend::DeviceView WeightView(const std::string &name) const;
  bool AllocateContext();
  bool BuildVisionBindings(const int32_t batch_count, OperatorGraphBindings *const bindings) const;
  bool BuildEmbeddingBindings(const int32_t text_token_count, const int32_t vision_token_count,
                              OperatorGraphBindings *const bindings) const;
  bool BuildVlmPrefixBindings(const int32_t prefix_token_count,
                              OperatorGraphBindings *const bindings,
                              OperatorIterationBinder *const binder) const;
  bool BuildExpertStepBindings(const int32_t step_index, const int32_t num_steps,
                               const memory::Buffer &adarms_buffer,
                               OperatorGraphBindings *const bindings,
                               OperatorIterationBinder *const binder) const;
  backend::ExecutionPlan *GetOrBuildVisionPlan(const int32_t batch_count);
  backend::ExecutionPlan *GetOrBuildPrefixPlan(const int32_t vision_token_count,
                                               const int32_t text_token_count);
  backend::ExecutionPlan *GetOrBuildExpertPlan(const int32_t num_steps);
  bool UploadInitialNoise(const Pi05ActionRequest &request);

  const Pi05Model &model_;
  std::unique_ptr<Pi05Processor> processor_;
  std::unique_ptr<ExecutionContext> context_;
  bool is_initialized_ = false;
};

} // namespace pi05
} // namespace inference
} // namespace omni_runtime

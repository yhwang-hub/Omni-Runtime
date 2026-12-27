#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "Omni-Runtime/backend/backend.h"
#include "Omni-Runtime/graph/pipeline/pipeline_include.h"
#include "Omni-Runtime/inference/executor/model_executor.h"
#include "Omni-Runtime/inference/inference_graph/operator_graph.h"
#include "Omni-Runtime/memory/buffer.h"
#include "Omni-Runtime/models/alpamayo/config_define.h"
#include "Omni-Runtime/models/alpamayo/dflash2_drafter.h"
#include "Omni-Runtime/models/alpamayo/processor.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {

class AlpamayoModel;

class AlpamayoExecutor final : public ModelExecutor {
public:
  explicit AlpamayoExecutor(const AlpamayoModel &model);
  ~AlpamayoExecutor() override;
  bool Init() override;
  bool Execute(const ModelRequest &request, ModelResult *const result) override;

  // End-to-end VLA driving inference: multi-camera vision encoding -> VLM prefill ->
  // Chain-of-Causation decode -> 10-step GPU Flow-Matching Action Expert -> 64-waypoint trajectory.
  bool PredictTrajectory(const AlpamayoTrajectoryRequest &request,
                         AlpamayoTrajectoryResult *const result);

  // Shared-prefill multi-candidate trajectory sampling: encodes images and prefills the prompt
  // once, then runs batched K-candidate CoT decode (or DFlash2 speculative decode when K=1)
  // followed by resident dynamic-prefix Action Expert diffusion.
  bool PredictTrajectoryMultiSample(const AlpamayoTrajectoryRequest &request,
                                    const int32_t num_samples,
                                    std::vector<AlpamayoTrajectoryResult> *const results);

private:
  static constexpr int32_t kMaxVerifyTokens = 16;
  static constexpr int32_t kMaxBatchedSamples = 16;
  static constexpr int32_t kVisionPreprocessThreads = 8;

  struct LanguageWorkspaces final {
    memory::BufferPtr tokens;
    memory::BufferPtr positions;
    memory::BufferPtr hidden;
    memory::BufferPtr tapped_hidden;
    memory::BufferPtr normalized;
    memory::BufferPtr query;
    memory::BufferPtr key;
    memory::BufferPtr query_rotated;
    memory::BufferPtr key_rotated;
    memory::BufferPtr value;
    memory::BufferPtr attention;
    memory::BufferPtr projected;
    memory::BufferPtr ffn_hidden;
    memory::BufferPtr logits;
    memory::BufferPtr sample;
    memory::BufferPtr decode_partials;
  };

  struct VisionWorkspaces final {
    int32_t max_total_pixels = 0;
    int32_t max_total_tokens = 0;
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
    memory::BufferPtr projector_hidden;
    memory::BufferPtr embedding;
  };

  struct ExpertWorkspaces final {
    memory::BufferPtr action;
    memory::BufferPtr fourier;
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
    memory::BufferPtr ffn_hidden;
    memory::BufferPtr velocity;
  };

  struct BatchedCotWorkspaces final {
    int32_t allocated_batch = 0;
    int32_t max_suffix_tokens = 0;
    memory::BufferPtr suffix_key_cache;
    memory::BufferPtr suffix_value_cache;
    memory::BufferPtr tokens;
    memory::BufferPtr positions;
    memory::BufferPtr prefix_length;
    memory::BufferPtr suffix_step;
    memory::BufferPtr sampling_params;
    memory::BufferPtr seed_buffer;
    memory::BufferPtr logits;
  };

  struct EncodedVisionBatch final {
    memory::BufferPtr concatenated_embeddings;
    std::vector<AlpamayoImageSpan> image_spans;
    ImageSize first_input_size;
    ImageSize first_resized_size;
    int32_t total_vision_tokens = 0;
    double elapsed_ms = 0.0;
  };

  struct RequestState final {
    memory::BufferPtr key_cache;
    memory::BufferPtr value_cache;
    memory::BufferPtr decode_cache_position;
    int32_t cache_capacity = 0;
    int32_t used_token_count = 0;
    int32_t next_rope_position = 0;
    int32_t pending_token_id = -1;
    int32_t last_verify_count = 0;
    std::vector<int32_t> pending_verify_tokens;
    std::vector<int32_t> cached_tokens;
    std::string cached_single_image_path;
  };

  struct ExecutionContext final {
    size_t gpu_memory_bytes = 0U;
    backend::EventTimer compute_timer;
    LanguageWorkspaces language_workspaces;
    VisionWorkspaces vision_workspaces;
    ExpertWorkspaces expert_workspaces;
    BatchedCotWorkspaces batched_cot_workspaces;
    OperatorGraph embedding_graph;
    OperatorGraph language_graph;
    std::shared_ptr<graph::Pipeline> vision_preprocess_pipeline;
    std::unique_ptr<AlpamayoDFlash2Drafter> dflash2;
    std::unique_ptr<backend::ExecutionPlan> decode_plan;
    std::array<std::unique_ptr<backend::ExecutionPlan>, kMaxVerifyTokens + 1> verify_plans;
    std::unordered_map<uint64_t, std::unique_ptr<backend::ExecutionPlan>> vision_plans;
    std::unordered_map<int32_t, std::unique_ptr<backend::ExecutionPlan>> expert_plans;
    std::unordered_map<int32_t, std::unique_ptr<backend::ExecutionPlan>> batched_cot_plans;
  };

  bool ExecuteGeneration(const GenerationRequest &request, GenerationResult *const output);
  bool ExecuteLogitsEval(const LogitsEvalRequest &request, LogitsEvalResult *const output);
  bool ExecuteActionRequest(const ActionRequest &request, ActionResult *const output);

  bool AllocateKvCache(const int32_t capacity);
  bool AllocateWorkspaces();
  bool InitVisionPreprocessPipeline();
  bool EnsureVisionWorkspaces(const int32_t required_total_pixels);
  bool EnsureBatchedCotWorkspaces(const int32_t batch_count, const int32_t max_suffix_tokens);
  bool ResetState();
  bool BuildDecodePlan();
  bool PrepareVerifyPlan(const int32_t token_count);
  bool GetOrBuildBatchedCotPlan(const int32_t batch_count,
                                backend::ExecutionPlan **const plan_out);

  bool EncodeImages(const std::vector<AlpamayoCameraFrame> &frames,
                    EncodedVisionBatch *const batch);
  bool GetOrBuildVisionPlan(const int32_t resized_width, const int32_t resized_height,
                            const int32_t batch_count, backend::ExecutionPlan **const plan_out);

  bool RunPrefill(const AlpamayoPreparedPrompt &prompt, const EncodedVisionBatch &vision,
                  const bool enable_prefix_cache, const std::string &single_image_path,
                  int32_t *const first_token_id, int32_t *const prefill_delta,
                  int32_t *const cached_prefix, double *const prefill_time_ms);
  bool RunDecodeStep(int32_t *const token, double *const elapsed_ms);
  bool RunVerifyStep(const std::vector<int32_t> &input_tokens,
                     std::vector<int32_t> *const predictions, double *const elapsed_ms);
  bool CommitVerifyStep(const int32_t accepted_step_count, const int32_t next_token);
  bool RunSpeculativeCotDecode(const int32_t first_token_id, const int32_t max_cot_tokens,
                               const TextStreamCallback &stream_callback,
                               std::vector<int32_t> *const generated_token_ids,
                               std::string *const reasoning_text, bool *const is_anchor_reached,
                               double *const decode_time_ms);
  bool RunBatchedCotDecode(const AlpamayoTrajectoryRequest &request, const int32_t num_samples,
                           const int32_t prompt_used_tokens, const int32_t prompt_rope_pos,
                           const int32_t prefill_first_token_id,
                           const std::vector<float> &prompt_end_logits,
                           std::vector<std::vector<int32_t>> *const all_generated_ids,
                           std::vector<std::string> *const all_reasoning_texts,
                           std::vector<int32_t> *const all_suffix_lengths,
                           std::vector<bool> *const all_anchor_reached,
                           double *const total_decode_ms);
  bool CopyCandidateSuffixToSharedCache(const int32_t candidate_index, const int32_t prompt_length,
                                        const int32_t suffix_length);
  bool ReadLogitsAsFloat(std::vector<float> *const logits_f32) const;
  bool IsMaskedTrajectoryToken(const int32_t token_id) const;

  bool RunExpertDiffusion(const int32_t prefix_length, const int32_t rope_start_position,
                          const int32_t diffusion_steps, const float diffusion_temperature,
                          const uint64_t seed, const bool is_deterministic_noise,
                          std::vector<float> *const sampled_actions, double *const elapsed_ms);

  bool BuildVisionBindings(const int32_t resized_width, const int32_t resized_height,
                           const int32_t batch_count, OperatorGraphBindings *const bindings) const;
  bool BuildLanguageBindings(const int32_t token_count, const bool is_decode, const bool is_verify,
                             OperatorGraphBindings *const bindings) const;
  bool BindLanguageLayer(const std::string &variable, const int32_t layer,
                         OperatorGraphBindings *const bindings) const;
  bool BuildBatchedLanguageBindings(const int32_t batch_count,
                                    OperatorGraphBindings *const bindings) const;
  bool BindBatchedLanguageLayer(const std::string &variable, const int32_t layer,
                                OperatorGraphBindings *const bindings) const;
  bool BuildExpertBindings(const float timestep, const float dt,
                           OperatorGraphBindings *const bindings) const;
  bool BindExpertLayer(const std::string &variable, const int32_t layer,
                       OperatorGraphBindings *const bindings) const;

  backend::ScalarType RuntimeScalarType() const;
  size_t RuntimeElementSize() const;
  backend::DeviceView View(const std::string &name) const;

  const AlpamayoModel &model_;
  OperatorGraphConfig graph_config_;
  RequestState state_;
  std::unique_ptr<ExecutionContext> context_;
};

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime

#include "Omni-Runtime/models/qwen4/executor.h"
#include "Omni-Runtime/models/qwen4/model.h"

#include <algorithm>
#include <utility>

#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.h"
#include "Omni-Runtime/inference/generation/autoregressive_runner.h"
#include "Omni-Runtime/models/components/qwen_vision/graph_binding.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen4 {

backend::ScalarType Qwen4Executor::ComputeType() const {
  return backend::ScalarType::kBFloat16;
}

Qwen4Executor::Qwen4Executor(const Qwen4Model &model)
    : model_(model), graph_config_(model.graph_config()) {
}

bool Qwen4Executor::Init() {
  ClearError();
  context_.decode_plan.reset();
  for (auto &plan : context_.verify_plans) {
    plan.reset();
  }
  context_.vision_plan.reset();
  context_.vision_plan_key = VisionPlanKey{};
  context_.dflash2.reset();
  context_.timer.reset();
  context_.buffers.clear();
  state_.layers.clear();
  context_.backend = model_.backend();
  context_.gpu_memory_bytes = model_.gpu_memory_bytes();
  context_.timer = std::make_unique<backend::EventTimer>();
  OMNI_RETURN_VAL_IF(!context_.timer->Initialize(context_.backend) || !AllocateStorage() ||
                         !ResetState() || !PrepareDecode(),
                     SetError(error_message().empty() ? "cannot initialize qwen4 execution storage"
                                                      : error_message()));
  if (model_.dflash2_model() != nullptr) {
    auto drafter = std::make_unique<DFlash2Drafter>(*model_.dflash2_model());
    const int32_t block_size = std::min(model_.config().draft_block_size(), kMaxVerifyTokens);
    OMNI_RETURN_VAL_IF(
        !drafter->Init(context_.backend, model_.weights().at("token_embd.weight"),
                       model_.weights().at("output.weight"), block_size,
                       &context_.gpu_memory_bytes),
        SetError("failed to initialize DFlash2 drafter: " + drafter->error_message()));
    context_.dflash2 = std::move(drafter);
  }
  return true;
}

bool Qwen4Executor::Execute(const ModelRequest &request, ModelResult *const result) {
  OMNI_RETURN_VAL_IF(result == nullptr, SetError("generation output is null"));
  const auto *const generation = std::get_if<GenerationRequest>(&request);
  auto *const output = std::get_if<GenerationResult>(result);
  OMNI_RETURN_VAL_IF(generation == nullptr || output == nullptr,
                     SetError("Qwen4 requires a text generation request and result"));
  ClearError();
  OMNI_RETURN_VAL_IF(context_.decode_plan == nullptr || model_.processor().tokenizer() == nullptr,
                     SetError("Qwen4 model is not initialized"));
  OMNI_RETURN_VAL_IF(!generation->auto_clamp_max_new_tokens &&
                         generation->max_new_tokens >= model_.config().max_context_tokens(),
                     SetError("invalid prompt or maximum generated token count"));
  OMNI_RETURN_VAL_IF(!ResetState(), false);

  qwen3::Prompt prompt;
  int32_t first_token = -1;
  OMNI_RETURN_VAL_IF(
      !EncodeImage(*generation, &prompt, output),
      SetError(error_message().empty() ? graph_config_.error_message() : error_message()));
  std::string processor_error;
  OMNI_RETURN_VAL_IF(!model_.processor().Prepare(*generation, model_.model_config().image_id,
                                                 model_.model_config().vocabulary_size,
                                                 model_.config().max_context_tokens(), &prompt,
                                                 &processor_error),
                     SetError(processor_error));
  GenerationRequest effective_request = *generation;
  if (effective_request.auto_clamp_max_new_tokens) {
    const int32_t remaining =
        model_.config().max_context_tokens() - static_cast<int32_t>(prompt.tokens.size());
    OMNI_RETURN_VAL_IF(remaining <= 0, SetError("prompt exceeds context capacity"));
    effective_request.max_new_tokens = std::min(effective_request.max_new_tokens, remaining);
  }
  OMNI_RETURN_VAL_IF(
      !Prefill(effective_request, prompt, &first_token, output),
      SetError(error_message().empty() ? graph_config_.error_message() : error_message()));
  const AutoregressiveRunner::DecodeStep decode_step = [this](int32_t *const token,
                                                              double *const elapsed_ms) {
    return RunDecodeStep(token, elapsed_ms);
  };
  AutoregressiveRunner::DraftStep draft_step;
  if (context_.dflash2 != nullptr) {
    draft_step = [this](const int32_t anchor_token, const int32_t max_draft_tokens,
                        std::vector<int32_t> *const drafts, double *const elapsed_ms) {
      OMNI_RETURN_VAL_IF(
          !context_.dflash2->Propose(anchor_token, max_draft_tokens, drafts, elapsed_ms),
          SetError(context_.dflash2->error_message()));
      return true;
    };
  }
  const AutoregressiveRunner::VerifyStep verify_step =
      [this](const std::vector<int32_t> &input_tokens, std::vector<int32_t> *const predictions,
             double *const elapsed_ms) {
        return RunVerifyStep(input_tokens, predictions, elapsed_ms);
      };
  const AutoregressiveRunner::CommitStep commit_step = [this](const int32_t accepted_step_count,
                                                              const int32_t next_token) {
    return CommitVerifyStep(accepted_step_count, next_token);
  };
  std::string runner_error;
  OMNI_RETURN_VAL_IF(
      !AutoregressiveRunner::RunSpeculativeWithDrafter(
          effective_request, first_token, model_.model_config().vocabulary_size,
          model_.model_config().end_of_sequence_id, model_.model_config().end_of_text_id,
          *model_.processor().tokenizer(), decode_step, draft_step, verify_step, commit_step,
          output, &runner_error),
      SetError(error_message().empty() ? runner_error : error_message()));
  return true;
}

bool Qwen4Executor::RunDecodeStep(int32_t *const token, double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(token == nullptr || elapsed_ms == nullptr || context_.decode_plan == nullptr ||
                         !context_.decode_plan->Run(sizeof(*token), token, elapsed_ms),
                     SetError("resident qwen4 decode graph execution failed"));
  if (context_.dflash2 != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dflash2->AppendContext(View("tapped_hidden"), 1),
                       SetError(context_.dflash2->error_message()));
  }
  ++state_.used_token_count;
  ++state_.next_rope_position;
  return true;
}

bool Qwen4Executor::PrepareVerifyPlan(const int32_t token_count) {
  OMNI_RETURN_VAL_IF(token_count < 2 || token_count > kMaxVerifyTokens,
                     SetError("invalid Qwen4 verify token count"));
  if (context_.verify_plans[static_cast<size_t>(token_count)] != nullptr) {
    return true;
  }
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!MakeLanguageNodes(token_count, 0, false, true, nullptr, &nodes), false);
  backend::Allocation readback = context_.buffers.at("sample")->allocation();
  readback.size_bytes = static_cast<size_t>(token_count) * sizeof(int32_t);
  OMNI_RETURN_VAL_IF(
      !context_.backend->CreateExecutionPlan(
          ComputeType(), nodes, readback,
          &context_.verify_plans[static_cast<size_t>(token_count)]),
      SetError("failed to prepare resident qwen4 verify graph"));
  return true;
}

bool Qwen4Executor::BackupRecurrentStates() {
  for (auto &layer_state : state_.layers) {
    if (layer_state.recurrent != nullptr) {
      OMNI_RETURN_VAL_IF(
          !layer_state.backup_convolution->CopyFromBuffer(*layer_state.convolution) ||
              !layer_state.backup_recurrent->CopyFromBuffer(*layer_state.recurrent),
          SetError("failed to backup GDN recurrent state"));
    }
    if (layer_state.ple_conv_state != nullptr) {
      OMNI_RETURN_VAL_IF(
          !layer_state.backup_ple_conv_state->CopyFromBuffer(*layer_state.ple_conv_state),
          SetError("failed to backup PLE conv state"));
    }
    if (layer_state.qsa_pending_keys != nullptr) {
      OMNI_RETURN_VAL_IF(
          !layer_state.backup_qsa_pending_keys->CopyFromBuffer(*layer_state.qsa_pending_keys) ||
              !layer_state.backup_qsa_pending_positions->CopyFromBuffer(
                  *layer_state.qsa_pending_positions),
          SetError("failed to backup QSA indexer state"));
    }
  }
  return true;
}

bool Qwen4Executor::PrepareReplayPlan(const int32_t step_count) {
  OMNI_RETURN_VAL_IF(step_count <= 0 || step_count >= kMaxVerifyTokens,
                     SetError("invalid Qwen4 recurrent replay step count"));
  auto &plan = context_.replay_plans[static_cast<size_t>(step_count)];
  if (plan != nullptr) {
    return true;
  }
  const auto &c = model_.model_config();
  const int32_t recurrent = c.recurrent_value_heads * c.recurrent_head_size;
  const int32_t channels = recurrent + 2 * c.recurrent_key_heads * c.recurrent_head_size;
  const backend::DeviceView convolved_view = View("convolved");
  const backend::DeviceView delta_view = View("delta");
  const backend::DeviceView hc_hidden_view = View("hc_hidden");
  const backend::DeviceView ple_gated_view = View("ple_gated");
  const backend::DeviceView qsa_index_q_view = View("qsa_index_q");
  const backend::DeviceView cache_pos_view = View("cache_position");
  std::vector<backend::ComputeNode> nodes;
  const auto push = [&nodes](backend::ComputeOperation op) {
    backend::ComputeNode node;
    node.operation = std::move(op);
    if (!nodes.empty()) {
      node.dependencies.push_back(static_cast<uint32_t>(nodes.size() - 1U));
    }
    nodes.push_back(std::move(node));
  };
  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    const auto &layer_state = state_.layers[static_cast<size_t>(layer)];
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    if (c.HasPle(layer)) {
      push(backend::DilatedCausalConv1dAdd{
          .input = layer_state.verify_ple_conv_in->view(),
          .residual = ple_gated_view,
          .weight = View(prefix + "ple.conv1d.weight"),
          .state = layer_state.ple_conv_state->view(),
          .token_count = step_count,
          .channels = c.hc_hidden_size(),
          .kernel_size = c.ple_conv_kernel,
          .dilation = c.ple_ngram_size,
          .hidden_state = hc_hidden_view,
      });
    }
    if (c.IsRecurrent(layer)) {
      push(backend::CausalConv1d{
          .input = layer_state.verify_qkv->view(),
          .weight = View(prefix + "ssm_conv1d.weight"),
          .state = layer_state.convolution->view(),
          .token_count = step_count,
          .channels = channels,
          .kernel_size = c.convolution_size,
          .output = convolved_view,
      });
      push(backend::GatedDeltaNet{
          .qkv = convolved_view,
          .alpha = layer_state.verify_alpha->view(),
          .beta = layer_state.verify_beta->view(),
          .decay_weight = View(prefix + "ssm_a_log"),
          .time_bias = View(prefix + "ssm_dt.bias"),
          .state = layer_state.recurrent->view(),
          .token_count = step_count,
          .key_head_count = c.recurrent_key_heads,
          .value_head_count = c.recurrent_value_heads,
          .head_size = c.recurrent_head_size,
          .epsilon = c.rms_norm_epsilon,
          .output = delta_view,
          .is_chunked = true,
          .is_log_decay = true,
      });
    } else {
      push(backend::QsaIndexCompress{
          .index_qk = layer_state.verify_qsa_qk->view(),
          .position_ids = View("positions"),
          .q_norm_weight = View(prefix + "qsa_q_norm.weight"),
          .k_norm_weight = View(prefix + "qsa_k_norm.weight"),
          .pending_keys = layer_state.qsa_pending_keys->view(),
          .pending_positions = layer_state.qsa_pending_positions->view(),
          .compressed_k_cache = layer_state.qsa_compressed_k->view(),
          .cache_position = cache_pos_view,
          .token_count = step_count,
          .start_position = 0,
          .index_n_heads = c.qsa_indexer_n_heads,
          .index_head_dim = c.qsa_indexer_head_dim,
          .compress_ratio = c.qsa_indexer_compress_ratio,
          .rotary_dim = c.rotary_size,
          .temporal_section = c.mrope_sections[0],
          .height_section = c.mrope_sections[1],
          .width_section = c.mrope_sections[2],
          .frequency_base = c.rope_frequency_base,
          .epsilon = c.rms_norm_epsilon,
          .cache_capacity = model_.config().max_context_tokens(),
          .index_q_output = qsa_index_q_view,
      });
    }
  }
  backend::Allocation readback = context_.buffers.at("cache_position")->allocation();
  readback.size_bytes = sizeof(int32_t);
  OMNI_RETURN_VAL_IF(
      !context_.backend->CreateExecutionPlan(ComputeType(), nodes, readback, &plan),
      SetError("failed to capture resident Qwen4 replay plan"));
  return true;
}

bool Qwen4Executor::ReplayRecurrentStates(const int32_t step_count) {
  OMNI_RETURN_VAL_IF(step_count <= 0 || step_count >= kMaxVerifyTokens,
                     SetError("invalid Qwen4 recurrent replay step count"));
  const auto &c = model_.model_config();
  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    auto &layer_state = state_.layers[static_cast<size_t>(layer)];
    if (c.HasPle(layer)) {
      OMNI_RETURN_VAL_IF(
          !layer_state.ple_conv_state->CopyFromBuffer(*layer_state.backup_ple_conv_state),
          SetError("failed to restore PLE conv state"));
    }
    if (c.IsRecurrent(layer)) {
      OMNI_RETURN_VAL_IF(
          !layer_state.convolution->CopyFromBuffer(*layer_state.backup_convolution) ||
              !layer_state.recurrent->CopyFromBuffer(*layer_state.backup_recurrent),
          SetError("failed to restore GDN recurrent state"));
    } else {
      OMNI_RETURN_VAL_IF(
          !layer_state.qsa_pending_keys->CopyFromBuffer(*layer_state.backup_qsa_pending_keys) ||
              !layer_state.qsa_pending_positions->CopyFromBuffer(
                  *layer_state.backup_qsa_pending_positions),
          SetError("failed to restore QSA indexer state"));
    }
  }
  OMNI_RETURN_VAL_IF(!PrepareReplayPlan(step_count), false);
  double elapsed_ms = 0.0;
  int32_t dummy_pos = 0;
  OMNI_RETURN_VAL_IF(
      !context_.replay_plans[static_cast<size_t>(step_count)]->Run(
          sizeof(dummy_pos), &dummy_pos, &elapsed_ms),
      SetError("resident Qwen4 replay plan execution failed"));
  return true;
}

bool Qwen4Executor::RunVerifyStep(const std::vector<int32_t> &input_tokens,
                                  std::vector<int32_t> *const predictions,
                                  double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(predictions == nullptr || elapsed_ms == nullptr,
                     SetError("invalid verify outputs"));
  const int32_t count = static_cast<int32_t>(input_tokens.size());
  OMNI_RETURN_VAL_IF(count < 2 || count > kMaxVerifyTokens ||
                         state_.used_token_count + count > model_.config().max_context_tokens(),
                     SetError("verify batch exceeds context capacity"));
  OMNI_RETURN_VAL_IF(!PrepareVerifyPlan(count) || !BackupRecurrentStates(), false);
  state_.last_verify_count = count;
  state_.pending_verify_tokens = input_tokens;
  std::vector<int32_t> positions(static_cast<size_t>(count) * 3U);
  for (int32_t axis = 0; axis < 3; ++axis) {
    for (int32_t index = 0; index < count; ++index) {
      positions[static_cast<size_t>(axis) * count + index] = state_.next_rope_position + index;
    }
  }
  OMNI_RETURN_VAL_IF(
      !context_.buffers.at("tokens")->CopyFromHost(input_tokens.data(),
                                                   static_cast<size_t>(count) * sizeof(int32_t)) ||
          !context_.buffers.at("positions")->CopyDataFromVector(positions),
      SetError("failed to upload verify inputs"));
  predictions->resize(static_cast<size_t>(count));
  auto &plan = context_.verify_plans[static_cast<size_t>(count)];
  OMNI_RETURN_VAL_IF(
      !plan->Run(static_cast<size_t>(count) * sizeof(int32_t), predictions->data(), elapsed_ms),
      SetError("resident qwen4 verify graph execution failed"));
  return true;
}

bool Qwen4Executor::CommitVerifyStep(const int32_t accepted_step_count, const int32_t next_token) {
  OMNI_RETURN_VAL_IF(accepted_step_count <= 0 || accepted_step_count > state_.last_verify_count,
                     SetError("invalid verify commit count"));
  if (accepted_step_count < state_.last_verify_count) {
    OMNI_RETURN_VAL_IF(!ReplayRecurrentStates(accepted_step_count), false);
  }
  // Advance host PLE n-gram history by exactly accepted_step_count tokens and sync to device.
  const int32_t hist_len = static_cast<int32_t>(state_.ple_history_host.size());
  if (hist_len > 0) {
    std::vector<int32_t> next_hist(static_cast<size_t>(hist_len), 0);
    const int32_t total = hist_len + accepted_step_count;
    for (int32_t i = 0; i < hist_len; ++i) {
      const int32_t src = total - hist_len + i;
      next_hist[static_cast<size_t>(i)] =
          src < hist_len ? state_.ple_history_host[static_cast<size_t>(src)]
                         : state_.pending_verify_tokens[static_cast<size_t>(src - hist_len)];
    }
    state_.ple_history_host = std::move(next_hist);
    OMNI_RETURN_VAL_IF(
        !context_.buffers.at("ple_history")->CopyDataFromVector(state_.ple_history_host),
        SetError("failed to commit PLE n-gram history"));
  }
  if (context_.dflash2 != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dflash2->AppendContext(View("tapped_hidden"), accepted_step_count),
                       SetError(context_.dflash2->error_message()));
  }
  state_.used_token_count += accepted_step_count;
  state_.next_rope_position += accepted_step_count;
  const int32_t positions[] = {state_.next_rope_position, state_.next_rope_position,
                               state_.next_rope_position};
  OMNI_RETURN_VAL_IF(
      !context_.buffers.at("positions")->CopyFromHost(positions, sizeof(positions)) ||
          !context_.buffers.at("cache_position")
               ->CopyFromHost(&state_.used_token_count, sizeof(state_.used_token_count)) ||
          !context_.buffers.at("sample")->CopyFromHost(&next_token, sizeof(next_token)),
      SetError("failed to commit speculative decode state"));
  return true;
}

bool Qwen4Executor::PrepareDecode() {
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!MakeLanguageNodes(1, 0, true, false, nullptr, &nodes), false);
  backend::Allocation readback = context_.buffers.at("sample")->allocation();
  readback.size_bytes = sizeof(int32_t);
  OMNI_RETURN_VAL_IF(!context_.backend->CreateExecutionPlan(ComputeType(), nodes, readback,
                                                            &context_.decode_plan),
                     SetError("failed to prepare resident qwen4 decode graph"));
  return true;
}

bool Qwen4Executor::Prefill(const GenerationRequest &request, const qwen3::Prompt &prompt,
                            int32_t *const next_token, GenerationResult *const result) {
  OMNI_RETURN_VAL_IF(next_token == nullptr || result == nullptr,
                     SetError("prefill output is null"));
  const int32_t total = static_cast<int32_t>(prompt.tokens.size());
  const auto &c = model_.model_config();
  for (int32_t first = 0; first < total;) {
    int32_t segment_end = total;
    if (prompt.image_offset > first) {
      segment_end = prompt.image_offset;
    } else if (first < prompt.image_offset + prompt.image_tokens) {
      segment_end = prompt.image_offset + prompt.image_tokens;
    }
    const int32_t count = std::min(kPrefillBatchTokens, segment_end - first);
    OMNI_RETURN_VAL_IF(count <= 0, SetError("invalid multimodal prefill segment"));
    std::vector<backend::ComputeNode> nodes;
    std::vector<backend::ComputeNode> embedding;
    OMNI_RETURN_VAL_IF(!MakeLanguageNodes(count, first, false, false, &embedding, &nodes), false);
    std::unique_ptr<backend::ExecutionPlan> plan;
    backend::Allocation readback = context_.buffers.at("sample")->allocation();
    readback.size_bytes = sizeof(int32_t);
    OMNI_RETURN_VAL_IF(
        !context_.backend->CreateExecutionPlan(ComputeType(), nodes, readback, &plan),
        SetError("failed to prepare qwen4 prefill graph"));
    std::vector<int32_t> positions(static_cast<size_t>(count) * 3U);
    for (int32_t axis = 0; axis < 3; ++axis) {
      std::copy_n(prompt.positions.begin() + static_cast<size_t>(axis) * total + first, count,
                  positions.begin() + static_cast<size_t>(axis) * count);
    }
    OMNI_RETURN_VAL_IF(!context_.timer->Start() ||
                           !context_.buffers.at("tokens")->CopyFromHost(
                               prompt.tokens.data() + first, count * sizeof(int32_t)) ||
                           !context_.buffers.at("positions")->CopyDataFromVector(positions),
                       SetError("failed to upload prefill inputs"));
    for (const auto &node : embedding) {
      OMNI_RETURN_VAL_IF(!context_.backend->Compute(ComputeType(), node.operation),
                         SetError("failed to execute token embedding"));
    }
    if (prompt.image_offset >= 0 && first >= prompt.image_offset &&
        first < prompt.image_offset + prompt.image_tokens) {
      const size_t scalar_bytes = backend::ElementBytes(ComputeType());
      const size_t bytes = static_cast<size_t>(count) * c.hidden_size * scalar_bytes;
      const auto source = memory::Buffer::CreateDeviceBufferView(
          context_.buffers.at("image_embedding"),
          static_cast<size_t>(first - prompt.image_offset) * c.hidden_size * scalar_bytes, bytes);
      const auto destination =
          memory::Buffer::CreateDeviceBufferView(context_.buffers.at("hidden"), 0U, bytes);
      OMNI_RETURN_VAL_IF(source == nullptr || destination == nullptr ||
                             !destination->CopyFromBuffer(*source),
                         SetError("failed to inject vision embeddings"));
    }
    double graph_ms = 0.0;
    double elapsed_ms = 0.0;
    OMNI_RETURN_VAL_IF(!plan->Run(sizeof(*next_token), next_token, &graph_ms) ||
                           !context_.timer->Stop(&elapsed_ms),
                       SetError("qwen4 prefill execution failed"));
    if (context_.dflash2 != nullptr) {
      OMNI_RETURN_VAL_IF(!context_.dflash2->AppendContext(View("tapped_hidden"), count),
                         SetError(context_.dflash2->error_message()));
    }
    result->prefill_time_ms += elapsed_ms;
    first += count;
  }
  const int32_t hist_len = static_cast<int32_t>(state_.ple_history_host.size());
  for (int32_t i = 0; i < hist_len; ++i) {
    const int32_t src = total - hist_len + i;
    state_.ple_history_host[static_cast<size_t>(i)] =
        src >= 0 ? prompt.tokens[static_cast<size_t>(src)] : c.end_of_text_id;
  }
  state_.used_token_count = total;
  state_.next_rope_position = prompt.next_position;
  const int32_t positions[] = {prompt.next_position, prompt.next_position, prompt.next_position};
  OMNI_RETURN_VAL_IF(
      !context_.buffers.at("positions")->CopyFromHost(positions, sizeof(positions)) ||
          !context_.buffers.at("cache_position")->CopyFromHost(&total, sizeof(total)),
      SetError("failed to initialize decode positions"));
  result->backend_name = "native_" + model_.compute_backend() + "(omni-runtime)";
  result->prefill_token_count = total;
  result->cached_prefix_token_count = 0;
  result->prompt_token_ids = prompt.tokens;
  result->vision_token_count = prompt.image_tokens;
  result->gpu_memory_bytes =
      context_.gpu_memory_bytes + context_.backend->compute_workspace_bytes();
  return true;
}

bool Qwen4Executor::EncodeImage(const GenerationRequest &request, qwen3::Prompt *const prompt,
                                GenerationResult *const result) {
  OMNI_RETURN_VAL_IF(prompt == nullptr || result == nullptr, SetError("vision output is null"));
  if (request.image_path.empty()) {
    return true;
  }
  const auto &v = model_.model_config().vision;
  std::vector<uint8_t> pixels;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  ImagePatchGrid grid;
  OMNI_RETURN_VAL_IF(!ImagePreprocessor::LoadImage(request.image_path, false, &pixels,
                                                   &width_pixels, &height_pixels) ||
                         !ImagePreprocessor::MakeGrid(width_pixels, height_pixels, v.patch_size,
                                                      v.merge_size, &grid),
                     SetError("cannot prepare input image"));
  OMNI_RETURN_VAL_IF(grid.merged_token_count > model_.config().max_context_tokens() ||
                         pixels.size() > context_.buffers.at("vision_source")->size_bytes(),
                     SetError("input image exceeds allocated context storage"));
  const VisionPlanKey key{
      .input_width_pixels = width_pixels,
      .input_height_pixels = height_pixels,
      .grid_height = grid.height_patches,
      .grid_width = grid.width_patches,
  };
  if (context_.vision_plan == nullptr || !(context_.vision_plan_key == key)) {
    context_.vision_plan.reset();
    auto bindings = Bindings();
    OMNI_RETURN_VAL_IF(
        !qwen3::BindVisionDimensions(v, grid, width_pixels, height_pixels, &bindings), false);
    std::vector<backend::ComputeNode> nodes;
    OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"vision"}, bindings, {}, &nodes), false);
    const auto readback = memory::Buffer::CreateDeviceBufferView(
        context_.buffers.at("image_embedding"), 0U, backend::ElementBytes(ComputeType()));
    OMNI_RETURN_VAL_IF(
        readback == nullptr ||
            !context_.backend->CreateExecutionPlan(ComputeType(), nodes, readback->allocation(),
                                                   &context_.vision_plan),
        SetError("failed to prepare qwen4 vision graph"));
    context_.vision_plan_key = key;
  }
  uint32_t sentinel = 0U;
  double graph_ms = 0.0;
  double elapsed_ms = 0.0;
  OMNI_RETURN_VAL_IF(!context_.timer->Start() ||
                         !context_.buffers.at("vision_source")->CopyDataFromVector(pixels) ||
                         !context_.vision_plan->Run(backend::ElementBytes(ComputeType()), &sentinel,
                                                    &graph_ms) ||
                         !context_.timer->Stop(&elapsed_ms),
                     SetError("qwen4 vision execution failed"));
  prompt->image_tokens = grid.merged_token_count;
  prompt->image_grid_height = grid.height_patches / v.merge_size;
  prompt->image_grid_width = grid.width_patches / v.merge_size;
  result->vision_time_ms = elapsed_ms;
  result->input_image_size = {.width_pixels = width_pixels, .height_pixels = height_pixels};
  result->resized_image_size = {.width_pixels = grid.width_patches * v.patch_size,
                                .height_pixels = grid.height_patches * v.patch_size};
  return true;
}

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime

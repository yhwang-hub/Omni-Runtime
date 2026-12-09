#include "Omni-Runtime/models/qwen3_5/executor.h"
#include "Omni-Runtime/models/qwen3_5/model.h"

#include <algorithm>
#include <utility>

#include "Omni-Runtime/utils/utils.h"
#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.h"
#include "Omni-Runtime/inference/common/logits_eval/logits_eval.h"
#include "Omni-Runtime/inference/generation/autoregressive_runner.h"
#include "Omni-Runtime/models/components/qwen_vision/graph_binding.h"

namespace omni_runtime {
namespace inference {
namespace qwen3_5 {

backend::ScalarType Qwen35Executor::ComputeType() const {
  return model_.config().compute_type() == ModelWeightType::kBFloat16
             ? backend::ScalarType::kBFloat16
             : backend::ScalarType::kFloat32;
}

Qwen35Executor::Qwen35Executor(const Qwen35Model &model)
    : model_(model), graph_config_(model.graph_config()) {
}

bool Qwen35Executor::Init() {
  ClearError();
  context_.decode_plan.reset();
  for (auto &plan : context_.verify_plans) {
    plan.reset();
  }
  context_.vision_plan.reset();
  context_.vision_plan_key = VisionPlanKey{};
  context_.dspine.reset();
  context_.timer.reset();
  context_.buffers.clear();
  state_.layers.clear();
  state_.checkpoints.clear();
  state_.cached_image_path.clear();
  state_.cached_image_tokens = 0;
  context_.backend = model_.backend();
  context_.gpu_memory_bytes = model_.gpu_memory_bytes();
  context_.timer = std::make_unique<backend::EventTimer>();
  OMNI_RETURN_VAL_IF(!context_.timer->Initialize(context_.backend) || !AllocateStorage() ||
                         !ResetState() || !PrepareDecode(),
                     SetError(error_message().empty() ? "cannot initialize model execution storage"
                                                      : error_message()));
  if (model_.dspine_model() != nullptr) {
    auto drafter = std::make_unique<DSpineDrafter>(*model_.dspine_model());
    const int32_t block_size = std::min(model_.config().draft_block_size(), kMaxVerifyTokens);
    OMNI_RETURN_VAL_IF(
        !drafter->Init(context_.backend, model_.weights().at("token_embd.weight"),
                       model_.weights().at("output.weight"), model_.is_output_weight_soa(),
                       block_size, &context_.gpu_memory_bytes),
        SetError("failed to initialize DSpine drafter: " + drafter->error_message()));
    context_.dspine = std::move(drafter);
  }
  return true;
}

bool Qwen35Executor::Execute(const ModelRequest &request, ModelResult *const result) {
  OMNI_RETURN_VAL_IF(result == nullptr, SetError("generation output is null"));
  if (const auto *const logits_req = std::get_if<LogitsEvalRequest>(&request)) {
    auto *const logits_out = std::get_if<LogitsEvalResult>(result);
    OMNI_RETURN_VAL_IF(logits_out == nullptr,
                       SetError("Qwen3.5 logits evaluation requires LogitsEvalResult"));
    return EvaluateLogits(*logits_req, logits_out);
  }
  const auto *const generation = std::get_if<GenerationRequest>(&request);
  auto *const output = std::get_if<GenerationResult>(result);
  OMNI_RETURN_VAL_IF(generation == nullptr || output == nullptr,
                     SetError("Qwen3.5 requires a text generation request and result"));
  ClearError();
  OMNI_RETURN_VAL_IF(context_.decode_plan == nullptr || model_.processor().tokenizer() == nullptr,
                     SetError("Qwen3.5 model is not initialized"));
  OMNI_RETURN_VAL_IF(!generation->auto_clamp_max_new_tokens &&
                         generation->max_new_tokens >= model_.config().max_context_tokens(),
                     SetError("invalid prompt or maximum generated token count"));
  if (!generation->enable_prefix_cache) {
    OMNI_RETURN_VAL_IF(!ResetState(), false);
  }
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
  if (context_.dspine != nullptr) {
    draft_step = [this](const int32_t anchor_token, const int32_t max_draft_tokens,
                        std::vector<int32_t> *const drafts, double *const elapsed_ms) {
      OMNI_RETURN_VAL_IF(!context_.dspine->Propose(anchor_token, max_draft_tokens, drafts,
                                                   elapsed_ms),
                         SetError(context_.dspine->error_message()));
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

bool Qwen35Executor::EvaluateLogits(const LogitsEvalRequest &request,
                                    LogitsEvalResult *const output) {
  ClearError();
  OMNI_RETURN_VAL_IF(output == nullptr, SetError("logits evaluation output is null"));
  OMNI_RETURN_VAL_IF(context_.decode_plan == nullptr || model_.processor().tokenizer() == nullptr,
                     SetError("Qwen3.5 model is not initialized"));
  std::vector<int32_t> tokens = request.token_ids;
  if (tokens.empty()) {
    OMNI_RETURN_VAL_IF(!model_.processor().tokenizer()->Encode(request.text, &tokens),
                       SetError("failed to tokenize text: " +
                                model_.processor().tokenizer()->error_message()));
  }
  const auto &c = model_.model_config();
  if (request.is_tokenize_only) {
    *output = LogitsEvalResult{};
    output->token_ids = std::move(tokens);
    output->vocabulary_size = c.vocabulary_size;
    output->backend_name = "native_" + model_.compute_backend() + "(omni-runtime)";
    return true;
  }
  OMNI_RETURN_VAL_IF(static_cast<int32_t>(tokens.size()) > model_.config().max_context_tokens(),
                     SetError("logits evaluation window exceeds max_context_tokens"));
  OMNI_RETURN_VAL_IF(!ResetState(), false);

  LogitsEvalHooks hooks;
  hooks.logits_buffer = context_.buffers.at("logits").get();
  hooks.scalar_type = ComputeType();
  hooks.vocabulary_size = c.vocabulary_size;
  hooks.max_verify_tokens = kMaxVerifyTokens;
  hooks.backend_name = "native_" + model_.compute_backend() + "(omni-runtime)";
  hooks.prefill_prefix = [this](const std::vector<int32_t> &prefix, double *const elapsed_ms) {
    const int32_t len = static_cast<int32_t>(prefix.size());
    qwen3::Prompt prompt;
    prompt.tokens = prefix;
    prompt.positions.resize(static_cast<size_t>(len) * 3U);
    for (int32_t axis = 0; axis < 3; ++axis) {
      for (int32_t i = 0; i < len; ++i) {
        prompt.positions[static_cast<size_t>(axis) * len + i] = i;
      }
    }
    prompt.image_offset = -1;
    prompt.image_tokens = 0;
    prompt.next_position = len;
    GenerationRequest gen_req;
    gen_req.max_new_tokens = 1;
    gen_req.enable_prefix_cache = false;
    GenerationResult gen_res;
    int32_t ignored_token = -1;
    OMNI_RETURN_VAL_IF(!Prefill(gen_req, prompt, &ignored_token, &gen_res), false);
    if (elapsed_ms != nullptr) {
      *elapsed_ms = gen_res.prefill_time_ms;
    }
    return true;
  };
  hooks.verify_chunk = [this](const std::vector<int32_t> &chunk, double *const elapsed_ms) {
    std::vector<int32_t> preds;
    return RunVerifyStep(chunk, &preds, elapsed_ms);
  };
  hooks.commit_chunk = [this](const int32_t chunk_len, const int32_t next_token) {
    return CommitVerifyStep(chunk_len, next_token);
  };
  hooks.decode_single = [this](const int32_t input_token, double *const elapsed_ms) {
    OMNI_RETURN_VAL_IF(
        !context_.buffers.at("sample")->CopyFromHost(&input_token, sizeof(input_token)),
        SetError("failed to upload single-step logits input token"));
    int32_t ignored_pred = -1;
    return RunDecodeStep(&ignored_pred, elapsed_ms);
  };
  std::string eval_error;
  OMNI_RETURN_VAL_IF(!RunLogitsEvaluationLoop(request, tokens, hooks, output, &eval_error),
                     SetError(error_message().empty() ? eval_error : error_message()));
  return true;
}

bool Qwen35Executor::RunDecodeStep(int32_t *const token, double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(token == nullptr || elapsed_ms == nullptr || context_.decode_plan == nullptr ||
                         !context_.decode_plan->Run(sizeof(*token), token, elapsed_ms),
                     SetError("resident decode graph execution failed"));
  if (context_.dspine != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dspine->AppendContext(View("tapped_hidden"), 1),
                       SetError(context_.dspine->error_message()));
  }
  if (state_.pending_token_id >= 0) {
    state_.cached_tokens.push_back(state_.pending_token_id);
  }
  state_.pending_token_id = *token;
  ++state_.used_token_count;
  ++state_.next_rope_position;
  return true;
}

bool Qwen35Executor::PrepareVerifyPlan(const int32_t token_count) {
  OMNI_RETURN_VAL_IF(token_count < 2 || token_count > kMaxVerifyTokens,
                     SetError("invalid Qwen3.5 verify token count"));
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
      SetError("failed to prepare resident verify graph"));
  return true;
}

bool Qwen35Executor::BackupRecurrentStates() {
  for (auto &layer_state : state_.layers) {
    if (layer_state.recurrent != nullptr) {
      OMNI_RETURN_VAL_IF(
          !layer_state.backup_convolution->CopyFromBuffer(*layer_state.convolution) ||
              !layer_state.backup_recurrent->CopyFromBuffer(*layer_state.recurrent),
          SetError("failed to backup recurrent layer state"));
    }
  }
  return true;
}

bool Qwen35Executor::ReplayRecurrentStates(const int32_t step_count) {
  OMNI_RETURN_VAL_IF(step_count <= 0 || step_count > kMaxVerifyTokens,
                     SetError("invalid recurrent replay step count"));
  const auto &c = model_.model_config();
  const int32_t recurrent = c.recurrent_value_heads * c.recurrent_head_size;
  const int32_t channels = recurrent + 2 * c.recurrent_key_heads * c.recurrent_head_size;
  const backend::DeviceView convolved_view = View("convolved");
  const backend::DeviceView delta_view = View("delta");
  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    if (!c.IsRecurrent(layer)) {
      continue;
    }
    auto &layer_state = state_.layers[static_cast<size_t>(layer)];
    OMNI_RETURN_VAL_IF(
        !layer_state.convolution->CopyFromBuffer(*layer_state.backup_convolution) ||
            !layer_state.recurrent->CopyFromBuffer(*layer_state.backup_recurrent),
        SetError("failed to restore recurrent layer state"));
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    const backend::CausalConv1d conv_op{
        .input = layer_state.verify_qkv->view(),
        .weight = View(prefix + "ssm_conv1d.weight"),
        .state = layer_state.convolution->view(),
        .token_count = step_count,
        .channels = channels,
        .kernel_size = c.convolution_size,
        .output = convolved_view,
    };
    const backend::GatedDeltaNet delta_op{
        .qkv = convolved_view,
        .alpha = layer_state.verify_alpha->view(),
        .beta = layer_state.verify_beta->view(),
        .decay_weight = View(prefix + (c.has_fp8_weights ? "ssm_a_log" : "ssm_a")),
        .time_bias = View(prefix + "ssm_dt.bias"),
        .state = layer_state.recurrent->view(),
        .token_count = step_count,
        .key_head_count = c.recurrent_key_heads,
        .value_head_count = c.recurrent_value_heads,
        .head_size = c.recurrent_head_size,
        .epsilon = c.rms_norm_epsilon,
        .output = delta_view,
        .is_chunked = c.has_fp8_weights,
        .is_log_decay = c.has_fp8_weights,
    };
    OMNI_RETURN_VAL_IF(!context_.backend->Compute(ComputeType(), conv_op) ||
                           !context_.backend->Compute(ComputeType(), delta_op),
                       SetError("failed to replay recurrent state"));
  }
  return true;
}

bool Qwen35Executor::RunVerifyStep(const std::vector<int32_t> &input_tokens,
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
  state_.pending_verify_tokens = input_tokens;
  auto &plan = context_.verify_plans[static_cast<size_t>(count)];
  OMNI_RETURN_VAL_IF(
      !plan->Run(static_cast<size_t>(count) * sizeof(int32_t), predictions->data(), elapsed_ms),
      SetError("resident verify graph execution failed"));
  return true;
}

bool Qwen35Executor::CommitVerifyStep(const int32_t accepted_step_count, const int32_t next_token) {
  OMNI_RETURN_VAL_IF(accepted_step_count <= 0 || accepted_step_count > state_.last_verify_count,
                     SetError("invalid verify commit count"));
  if (accepted_step_count < state_.last_verify_count) {
    OMNI_RETURN_VAL_IF(!ReplayRecurrentStates(accepted_step_count), false);
  }
  if (context_.dspine != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dspine->AppendContext(View("tapped_hidden"), accepted_step_count),
                       SetError(context_.dspine->error_message()));
  }
  for (int32_t index = 0; index < accepted_step_count &&
                          index < static_cast<int32_t>(state_.pending_verify_tokens.size());
       ++index) {
    state_.cached_tokens.push_back(state_.pending_verify_tokens[static_cast<size_t>(index)]);
  }
  state_.pending_token_id = next_token;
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

bool Qwen35Executor::PrepareDecode() {
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!MakeLanguageNodes(1, 0, true, false, nullptr, &nodes), false);
  backend::Allocation readback = context_.buffers.at("sample")->allocation();
  readback.size_bytes = sizeof(int32_t);
  OMNI_RETURN_VAL_IF(!context_.backend->CreateExecutionPlan(ComputeType(), nodes, readback,
                                                            &context_.decode_plan),
                     SetError("failed to prepare resident decode graph"));
  return true;
}

bool Qwen35Executor::SavePrefixCheckpoint(const std::vector<int32_t> &tokens,
                                          const std::string &image_path,
                                          const int32_t next_rope_position) {
  for (const PrefixCheckpoint &existing : state_.checkpoints) {
    if (existing.tokens == tokens && existing.image_path == image_path) {
      return true;
    }
  }
  if (state_.checkpoints.size() >= kMaxPrefixCheckpoints) {
    state_.checkpoints.erase(state_.checkpoints.begin());
  }
  PrefixCheckpoint checkpoint;
  checkpoint.tokens = tokens;
  checkpoint.image_path = image_path;
  checkpoint.next_rope_position = next_rope_position;
  size_t ignored_bytes = 0U;
  for (const LayerState &layer_state : state_.layers) {
    if (layer_state.recurrent == nullptr) {
      continue;
    }
    memory::BufferPtr conv_copy;
    memory::BufferPtr rec_copy;
    OMNI_RETURN_VAL_IF(
        !memory::AllocateDeviceBuffer(context_.backend, layer_state.convolution->size_bytes(),
                                      &ignored_bytes, &conv_copy) ||
            !memory::AllocateDeviceBuffer(context_.backend, layer_state.recurrent->size_bytes(),
                                          &ignored_bytes, &rec_copy) ||
            !conv_copy->CopyFromBuffer(*layer_state.convolution) ||
            !rec_copy->CopyFromBuffer(*layer_state.recurrent),
        SetError("failed to save recurrent prefix checkpoint"));
    checkpoint.conv_states.push_back(std::move(conv_copy));
    checkpoint.recurrent_states.push_back(std::move(rec_copy));
  }
  if (context_.dspine != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dspine->SaveState(&checkpoint.dspine_snapshot),
                       SetError("failed to save DSpine prefix checkpoint"));
    checkpoint.has_dspine = true;
  }
  state_.checkpoints.push_back(std::move(checkpoint));
  return true;
}

bool Qwen35Executor::RestorePrefixCheckpoint(const PrefixCheckpoint &checkpoint) {
  size_t rec_index = 0U;
  for (auto &layer_state : state_.layers) {
    if (layer_state.recurrent == nullptr) {
      continue;
    }
    OMNI_RETURN_VAL_IF(
        rec_index >= checkpoint.conv_states.size() ||
            rec_index >= checkpoint.recurrent_states.size() ||
            !layer_state.convolution->CopyFromBuffer(*checkpoint.conv_states[rec_index]) ||
            !layer_state.recurrent->CopyFromBuffer(*checkpoint.recurrent_states[rec_index]),
        SetError("failed to restore recurrent prefix checkpoint"));
    ++rec_index;
  }
  if (context_.dspine != nullptr && checkpoint.has_dspine) {
    OMNI_RETURN_VAL_IF(!context_.dspine->RestoreState(checkpoint.dspine_snapshot),
                       SetError(context_.dspine->error_message()));
  }
  state_.used_token_count = static_cast<int32_t>(checkpoint.tokens.size());
  state_.next_rope_position = checkpoint.next_rope_position;
  state_.cached_tokens = checkpoint.tokens;
  return true;
}

bool Qwen35Executor::Prefill(const GenerationRequest &request, const qwen3::Prompt &prompt,
                             int32_t *const next_token, GenerationResult *const result) {
  OMNI_RETURN_VAL_IF(next_token == nullptr || result == nullptr,
                     SetError("prefill output is null"));
  const int32_t total = static_cast<int32_t>(prompt.tokens.size());
  const auto &c = model_.model_config();
  const auto is_strict_prefix = [&](const std::vector<int32_t> &prefix,
                                    const std::string &prefix_image) {
    if (prefix.empty() || static_cast<int32_t>(prefix.size()) >= total) {
      return false;
    }
    if (prompt.image_offset >= 0 &&
        static_cast<int32_t>(prefix.size()) > prompt.image_offset &&
        (prefix_image != request.image_path ||
         static_cast<int32_t>(prefix.size()) < prompt.image_offset + prompt.image_tokens)) {
      return false;
    }
    return std::equal(prefix.begin(), prefix.end(), prompt.tokens.begin());
  };
  int32_t start = 0;
  if (request.enable_prefix_cache) {
    if (is_strict_prefix(state_.cached_tokens, state_.cached_image_path) &&
        static_cast<int32_t>(state_.cached_tokens.size()) == state_.used_token_count) {
      start = state_.used_token_count;
    } else {
      const PrefixCheckpoint *best = nullptr;
      for (const PrefixCheckpoint &checkpoint : state_.checkpoints) {
        if (is_strict_prefix(checkpoint.tokens, checkpoint.image_path) &&
            (best == nullptr || checkpoint.tokens.size() > best->tokens.size())) {
          best = &checkpoint;
        }
      }
      if (best != nullptr) {
        OMNI_RETURN_VAL_IF(!RestorePrefixCheckpoint(*best), false);
        start = static_cast<int32_t>(best->tokens.size());
      } else {
        OMNI_RETURN_VAL_IF(!ResetState(), false);
      }
    }
  }
  for (int32_t first = start; first < total;) {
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
        SetError("failed to prepare prefill graph"));
    std::vector<int32_t> positions(static_cast<size_t>(count) * 3U);
    for (int32_t axis = 0; axis < 3; ++axis) {
      std::copy_n(prompt.positions.begin() + static_cast<size_t>(axis) * total + first, count,
                  positions.begin() + static_cast<size_t>(axis) * count);
    }
    OMNI_RETURN_VAL_IF(!context_.timer->Start() ||
                           !context_.buffers.at("tokens")->CopyFromHost(
                               prompt.tokens.data() + first, count * sizeof(int32_t)) ||
                           !context_.buffers.at("positions")->CopyDataFromVector(positions),
                       SetError("failed to execute token embedding"));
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
                       SetError("prefill execution failed"));
    if (context_.dspine != nullptr) {
      OMNI_RETURN_VAL_IF(!context_.dspine->AppendContext(View("tapped_hidden"), count),
                         SetError(context_.dspine->error_message()));
    }
    result->prefill_time_ms += elapsed_ms;
    first += count;
  }
  state_.used_token_count = total;
  state_.next_rope_position = prompt.next_position;
  state_.cached_tokens = prompt.tokens;
  state_.pending_token_id = *next_token;
  if (request.enable_prefix_cache && (prompt.image_tokens > 0 || total >= 64)) {
    OMNI_RETURN_VAL_IF(!SavePrefixCheckpoint(prompt.tokens, request.image_path,
                                             prompt.next_position),
                       false);
  }
  const int32_t positions[] = {prompt.next_position, prompt.next_position, prompt.next_position};
  OMNI_RETURN_VAL_IF(
      !context_.buffers.at("positions")->CopyFromHost(positions, sizeof(positions)) ||
          !context_.buffers.at("cache_position")->CopyFromHost(&total, sizeof(total)),
      SetError("failed to initialize decode positions"));
  result->backend_name = "native_" + model_.compute_backend() + "(omni-runtime)";
  result->prefill_token_count = total - start;
  result->cached_prefix_token_count = start;
  result->prompt_token_ids = prompt.tokens;
  result->vision_token_count = prompt.image_tokens;
  result->gpu_memory_bytes =
      context_.gpu_memory_bytes + context_.backend->compute_workspace_bytes();
  return true;
}

bool Qwen35Executor::EncodeImage(const GenerationRequest &request, qwen3::Prompt *const prompt,
                                 GenerationResult *const result) {
  OMNI_RETURN_VAL_IF(prompt == nullptr || result == nullptr, SetError("vision output is null"));
  if (request.image_path.empty()) {
    return true;
  }
  if (request.enable_prefix_cache && request.image_path == state_.cached_image_path &&
      state_.cached_image_tokens > 0) {
    prompt->image_tokens = state_.cached_image_tokens;
    prompt->image_grid_height = state_.cached_image_grid_height;
    prompt->image_grid_width = state_.cached_image_grid_width;
    result->vision_time_ms = 0.0;
    result->is_vision_cache_hit = true;
    result->input_image_size = state_.cached_input_image_size;
    result->resized_image_size = state_.cached_resized_image_size;
    return true;
  }
  const auto &v = model_.model_config().vision;
  std::vector<uint8_t> pixels;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  ImagePatchGrid grid;
  const int32_t max_vision_tokens =
      std::min(3072, std::max(64, model_.config().max_context_tokens() / 2));
  OMNI_RETURN_VAL_IF(!ImagePreprocessor::LoadImage(request.image_path,
                                                   !model_.model_config().has_fp8_weights, &pixels,
                                                   &width_pixels, &height_pixels) ||
                         !ImagePreprocessor::MakeBoundedGrid(width_pixels, height_pixels,
                                                             v.patch_size, v.merge_size,
                                                             max_vision_tokens, &grid),
                     SetError("cannot prepare input image"));
  const ImageSize original_size = {.width_pixels = width_pixels, .height_pixels = height_pixels};
  const int32_t target_width = grid.width_patches * v.patch_size;
  const int32_t target_height = grid.height_patches * v.patch_size;
  if (pixels.size() > context_.buffers.at("vision_source")->size_bytes()) {
    std::vector<uint8_t> resized;
    OMNI_RETURN_VAL_IF(
        !ImagePreprocessor::ResizeRgbBilinear(pixels, width_pixels, height_pixels, target_width,
                                              target_height, &resized),
        SetError("failed to downsample oversized input image"));
    pixels = std::move(resized);
    width_pixels = target_width;
    height_pixels = target_height;
  }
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
        context_.buffers.at("image_embedding"), 0U, sizeof(float));
    OMNI_RETURN_VAL_IF(readback == nullptr ||
                           !context_.backend->CreateExecutionPlan(ComputeType(), nodes,
                                                                  readback->allocation(),
                                                                  &context_.vision_plan),
                       SetError("failed to prepare vision execution graph"));
    context_.vision_plan_key = key;
  }
  float first_embedding = 0.0F;
  double graph_time_ms = 0.0;
  OMNI_RETURN_VAL_IF(
      !context_.timer->Start() ||
          !context_.buffers.at("vision_source")->CopyDataFromVector(pixels) ||
          !context_.vision_plan->Run(sizeof(first_embedding), &first_embedding, &graph_time_ms) ||
          !context_.timer->Stop(&result->vision_time_ms),
      SetError("vision execution failed"));
  prompt->image_tokens = grid.merged_token_count;
  prompt->image_grid_height = grid.height_patches / v.merge_size;
  prompt->image_grid_width = grid.width_patches / v.merge_size;
  result->input_image_size = original_size;
  result->resized_image_size = {target_width, target_height};
  state_.cached_image_path = request.image_path;
  state_.cached_image_tokens = prompt->image_tokens;
  state_.cached_image_grid_height = prompt->image_grid_height;
  state_.cached_image_grid_width = prompt->image_grid_width;
  state_.cached_input_image_size = result->input_image_size;
  state_.cached_resized_image_size = result->resized_image_size;
  return true;
}

} // namespace qwen3_5
} // namespace inference
} // namespace omni_runtime

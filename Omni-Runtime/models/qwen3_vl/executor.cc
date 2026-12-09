#include "Omni-Runtime/models/qwen3_vl/executor.h"
#include "Omni-Runtime/models/qwen3_vl/model.h"

#include <algorithm>

#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.h"
#include "Omni-Runtime/inference/common/logits_eval/logits_eval.h"
#include "Omni-Runtime/inference/generation/autoregressive_runner.h"
#include "Omni-Runtime/models/components/qwen_vision/graph_binding.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen3_vl {

Qwen3VLExecutor::Qwen3VLExecutor(const Qwen3VLModel &model)
    : model_(model), graph_config_(model.graph_config()) {
}

bool Qwen3VLExecutor::Init() {
  ClearError();
  context_ = std::make_unique<ExecutionContext>();
  state_ = RequestState{};
  context_->gpu_memory_bytes = model_.data().gpu_memory_bytes;
  OMNI_RETURN_VAL_IF(!model_.data().has_weights_loaded ||
                         !context_->compute_timer.Initialize(model_.data().backend) ||
                         !AllocateKvCache(model_.data().config.max_context_tokens()) ||
                         !AllocateWorkspaces(),
                     SetError("failed to initialize Qwen3-VL compute storage"));
  context_->gpu_memory_bytes += model_.data().backend->compute_workspace_bytes();
  OMNI_RETURN_VAL_IF(!BuildGraph(), SetError(error_message().empty() ? graph_config_.error_message()
                                                                     : error_message()));
  return true;
}

bool Qwen3VLExecutor::Execute(const ModelRequest &request, ModelResult *const result) {
  OMNI_RETURN_VAL_IF(result == nullptr, SetError("generation result is null"));
  if (const auto *const logits_req = std::get_if<LogitsEvalRequest>(&request)) {
    auto *const logits_out = std::get_if<LogitsEvalResult>(result);
    OMNI_RETURN_VAL_IF(logits_out == nullptr,
                       SetError("Qwen3-VL logits evaluation requires LogitsEvalResult"));
    return EvaluateLogits(*logits_req, logits_out);
  }
  const auto *const generation = std::get_if<GenerationRequest>(&request);
  auto *const output = std::get_if<GenerationResult>(result);
  OMNI_RETURN_VAL_IF(generation == nullptr || output == nullptr,
                     SetError("Qwen3-VL requires a text generation request and result"));
  ClearError();
  OMNI_RETURN_VAL_IF(context_ == nullptr || context_->decode_plan == nullptr,
                     SetError("Qwen3-VL executor is not initialized"));
  if (!generation->enable_prefix_cache) {
    OMNI_RETURN_VAL_IF(!ResetState(), SetError("failed to reset generation"));
  }
  GenerationContext context;
  context.enable_prefix_cache = generation->enable_prefix_cache;
  context.image_path = generation->image_path;
  OMNI_RETURN_VAL_IF(
      !RunVision(*generation, &context, output) || !PreparePrompt(*generation, &context),
      SetError(error_message().empty() ? graph_config_.error_message() : error_message()));
  GenerationRequest effective_request = *generation;
  if (effective_request.auto_clamp_max_new_tokens) {
    const int32_t remaining = state_.cache_capacity - static_cast<int32_t>(context.tokens.size());
    OMNI_RETURN_VAL_IF(remaining <= 0, SetError("prompt exceeds context capacity"));
    effective_request.max_new_tokens = std::min(effective_request.max_new_tokens, remaining);
  }
  OMNI_RETURN_VAL_IF(
      !RunPrefill(&context, output) || !RunDecode(effective_request, context.next_token_id, output),
      SetError(error_message().empty() ? graph_config_.error_message() : error_message()));
  return true;
}

bool Qwen3VLExecutor::EvaluateLogits(const LogitsEvalRequest &request,
                                     LogitsEvalResult *const output) {
  ClearError();
  OMNI_RETURN_VAL_IF(output == nullptr, SetError("logits evaluation output is null"));
  OMNI_RETURN_VAL_IF(context_ == nullptr || context_->decode_plan == nullptr ||
                         model_.processor().tokenizer() == nullptr,
                     SetError("Qwen3-VL executor is not initialized"));
  std::vector<int32_t> tokens = request.token_ids;
  if (tokens.empty()) {
    OMNI_RETURN_VAL_IF(!model_.processor().tokenizer()->Encode(request.text, &tokens),
                       SetError("failed to tokenize text: " +
                                model_.processor().tokenizer()->error_message()));
  }
  const auto &c = model_.data().model_config;
  const std::string backend_name =
      std::string("native_") + backend::BackendName(model_.data().backend->kind()) + "(omni-runtime)";
  if (request.is_tokenize_only) {
    *output = LogitsEvalResult{};
    output->token_ids = std::move(tokens);
    output->vocabulary_size = c.vocabulary_size;
    output->backend_name = backend_name;
    return true;
  }
  OMNI_RETURN_VAL_IF(static_cast<int32_t>(tokens.size()) > state_.cache_capacity,
                     SetError("logits evaluation window exceeds cache capacity"));
  OMNI_RETURN_VAL_IF(!ResetState(), SetError("failed to reset Qwen3-VL state"));

  LogitsEvalHooks hooks;
  hooks.logits_buffer = context_->language_workspaces.logits.get();
  hooks.scalar_type = RuntimeScalarType();
  hooks.vocabulary_size = c.vocabulary_size;
  hooks.max_verify_tokens = kMaxVerifyTokens;
  hooks.backend_name = backend_name;
  hooks.prefill_prefix = [this](const std::vector<int32_t> &prefix, double *const elapsed_ms) {
    const int32_t len = static_cast<int32_t>(prefix.size());
    GenerationContext ctx;
    ctx.enable_prefix_cache = false;
    ctx.tokens = prefix;
    ctx.positions.resize(static_cast<size_t>(len) * 3U);
    for (int32_t axis = 0; axis < 3; ++axis) {
      for (int32_t i = 0; i < len; ++i) {
        ctx.positions[static_cast<size_t>(axis) * len + i] = i;
      }
    }
    ctx.image_offset = -1;
    ctx.image_tokens = 0;
    ctx.next_position = len;
    GenerationResult gen_res;
    OMNI_RETURN_VAL_IF(!RunPrefill(&ctx, &gen_res), false);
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
        !context_->language_workspaces.sample->CopyFromHost(&input_token, sizeof(input_token)),
        SetError("failed to upload single-step logits input token"));
    int32_t ignored_pred = -1;
    return RunDecodeStep(&ignored_pred, elapsed_ms);
  };
  std::string eval_error;
  OMNI_RETURN_VAL_IF(!RunLogitsEvaluationLoop(request, tokens, hooks, output, &eval_error),
                     SetError(error_message().empty() ? eval_error : error_message()));
  return true;
}

bool Qwen3VLExecutor::PreparePrompt(const GenerationRequest &request,
                                    GenerationContext *const context) {
  OMNI_RETURN_VAL_IF(context == nullptr, SetError("prompt context is null"));
  const auto &features = context->vision_features;
  if (features.embedding != nullptr) {
    OMNI_RETURN_VAL_IF(features.token_count <= 0,
                       SetError("Qwen3-VL image placeholder or vision features are invalid"));
    context->image_tokens = features.token_count;
    context->image_grid_height = features.merged_grid_height;
    context->image_grid_width = features.merged_grid_width;
  }
  std::string processor_error;
  OMNI_RETURN_VAL_IF(!model_.processor().Prepare(
                         request, model_.data().model_config.special_tokens.image_id,
                         model_.data().model_config.vocabulary_size,
                         model_.data().config.max_context_tokens(), context, &processor_error),
                     SetError(processor_error));
  return true;
}

bool Qwen3VLExecutor::RunPrefill(GenerationContext *const context, GenerationResult *const result) {
  OMNI_RETURN_VAL_IF(context == nullptr || result == nullptr, SetError("prefill outputs are null"));
  const int32_t count = static_cast<int32_t>(context->tokens.size());
  int32_t prefix_match = 0;
  if (context->enable_prefix_cache && !state_.cached_tokens.empty()) {
    const int32_t max_match = std::min(static_cast<int32_t>(state_.cached_tokens.size()),
                                       std::min(state_.used_token_count, count - 1));
    while (prefix_match < max_match &&
           state_.cached_tokens[static_cast<size_t>(prefix_match)] ==
               context->tokens[static_cast<size_t>(prefix_match)]) {
      ++prefix_match;
    }
    if (context->image_offset >= 0 && prefix_match > context->image_offset) {
      if (context->image_path != state_.cached_image_path ||
          prefix_match < context->image_offset + context->image_tokens) {
        prefix_match = context->image_offset;
      }
    }
  }
  state_.used_token_count = prefix_match;
  context->prefill_prefix_offset = prefix_match;
  const int32_t delta = count - prefix_match;
  OperatorGraphBindings bindings;
  OMNI_RETURN_VAL_IF(!BuildLanguageBindings(delta, false, false, *context, &bindings),
                     SetError("failed to bind Qwen3-VL prefill graph"));
  const OperatorIterationBinder bind_layer =
      [this, context](const std::string &variable, const int32_t layer,
                      OperatorGraphBindings *const iteration) {
        return BindLanguageLayer(variable, layer, *context, false, iteration);
      };
  std::vector<backend::ComputeNode> embedding;
  std::vector<backend::ComputeNode> language;
  OMNI_RETURN_VAL_IF(
      !graph_config_.AppendSections({"embedding"}, bindings, bind_layer, &embedding) ||
          !graph_config_.AppendSections({"language"}, bindings, bind_layer, &language),
      false);
  OMNI_RETURN_VAL_IF(!context_->embedding_graph.Prepare("qwen3_vl/embedding", model_.data().backend,
                                                        RuntimeScalarType(), embedding),
                     SetError(context_->embedding_graph.error_message()));
  OMNI_RETURN_VAL_IF(!context_->language_graph.Prepare("qwen3_vl/language", model_.data().backend,
                                                       RuntimeScalarType(), language),
                     SetError(context_->language_graph.error_message()));
  std::vector<int32_t> delta_positions(static_cast<size_t>(delta) * 3U);
  for (int32_t axis = 0; axis < 3; ++axis) {
    std::copy_n(context->positions.begin() + static_cast<size_t>(axis) * count + prefix_match,
                delta, delta_positions.begin() + static_cast<size_t>(axis) * delta);
  }
  const auto &workspace = context_->language_workspaces;
  OMNI_RETURN_VAL_IF(
      !context_->compute_timer.Start() ||
          !workspace.tokens->CopyFromHost(context->tokens.data() + prefix_match,
                                          static_cast<size_t>(delta) * sizeof(int32_t)) ||
          !workspace.positions->CopyDataFromVector(delta_positions) ||
          !context_->embedding_graph.Run(),
      SetError("Qwen3-VL embedding graph failed: " + context_->embedding_graph.error_message()));
  if (context->vision_features.embedding != nullptr && prefix_match <= context->image_offset) {
    const size_t row_bytes =
        static_cast<size_t>(model_.data().model_config.hidden_size) * RuntimeElementSize();
    const size_t embedding_bytes =
        static_cast<size_t>(context->vision_features.token_count) * row_bytes;
    const memory::BufferPtr source = memory::Buffer::CreateDeviceBufferView(
        context->vision_features.embedding, 0U, embedding_bytes);
    const memory::BufferPtr destination = memory::Buffer::CreateDeviceBufferView(
        workspace.hidden, static_cast<size_t>(context->image_offset - prefix_match) * row_bytes,
        embedding_bytes);
    OMNI_RETURN_VAL_IF(source == nullptr || destination == nullptr ||
                           !destination->CopyFromBuffer(*source),
                       SetError("failed to inject Qwen3-VL vision embedding"));
  }
  OMNI_RETURN_VAL_IF(
      !context_->language_graph.Run() || !context_->compute_timer.Stop(&context_->step_time_ms) ||
          !workspace.sample->CopyToHost(sizeof(context->next_token_id), &context->next_token_id),
      SetError("Qwen3-VL language graph failed: " + context_->language_graph.error_message()));
  state_.used_token_count = count;
  state_.cached_tokens = context->tokens;
  state_.pending_token_id = context->next_token_id;
  state_.next_rope_position =
      *std::max_element(context->positions.begin(), context->positions.end()) + 1;
  const int32_t positions[] = {state_.next_rope_position, state_.next_rope_position,
                               state_.next_rope_position};
  OMNI_RETURN_VAL_IF(!workspace.positions->CopyFromHost(positions, sizeof(positions)) ||
                         !state_.decode_cache_position->CopyFromHost(
                             &state_.used_token_count, sizeof(state_.used_token_count)),
                     SetError("failed to initialize Qwen3-VL resident decode positions"));
  result->backend_name = std::string("native_") +
                         backend::BackendName(model_.data().backend->kind()) + "(omni-runtime)";
  result->prefill_token_count = delta;
  result->cached_prefix_token_count = prefix_match;
  result->vision_token_count = context->vision_features.token_count;
  result->prompt_token_ids = context->tokens;
  result->prefill_time_ms = context_->step_time_ms;
  result->gpu_memory_bytes = context_->gpu_memory_bytes;
  return true;
}

bool Qwen3VLExecutor::RunDecode(const GenerationRequest &request, const int32_t first_token_id,
                                GenerationResult *const result) {
  OMNI_RETURN_VAL_IF(result == nullptr, SetError("decode result is null"));
  const auto &special_tokens = model_.data().model_config.special_tokens;
  const AutoregressiveRunner::DecodeStep decode_step = [this](int32_t *const token,
                                                              double *const elapsed_ms) {
    return RunDecodeStep(token, elapsed_ms);
  };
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
      !AutoregressiveRunner::RunSpeculative(
          request, first_token_id, model_.data().model_config.vocabulary_size,
          special_tokens.end_of_sequence_id, special_tokens.end_of_text_id,
          *model_.processor().tokenizer(), decode_step, verify_step, commit_step, result,
          &runner_error),
      SetError(error_message().empty() ? runner_error : error_message()));
  result->gpu_memory_bytes = context_->gpu_memory_bytes;
  return true;
}

bool Qwen3VLExecutor::RunDecodeStep(int32_t *const token, double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(token == nullptr || elapsed_ms == nullptr || context_ == nullptr ||
                         context_->decode_plan == nullptr ||
                         state_.used_token_count >= state_.cache_capacity ||
                         !context_->decode_plan->Run(sizeof(*token), token, elapsed_ms),
                     SetError("Qwen3-VL decode operator graph failed"));
  context_->step_time_ms = *elapsed_ms;
  if (state_.pending_token_id >= 0) {
    state_.cached_tokens.push_back(state_.pending_token_id);
  }
  state_.pending_token_id = *token;
  ++state_.used_token_count;
  ++state_.next_rope_position;
  return true;
}

bool Qwen3VLExecutor::PrepareVerifyPlan(const int32_t token_count) {
  OMNI_RETURN_VAL_IF(context_ == nullptr || token_count < 2 || token_count > kMaxVerifyTokens,
                     SetError("invalid Qwen3-VL verify token count"));
  if (context_->verify_plans[static_cast<size_t>(token_count)] != nullptr) {
    return true;
  }
  const GenerationContext context;
  OperatorGraphBindings bindings;
  OMNI_RETURN_VAL_IF(!BuildLanguageBindings(token_count, false, true, context, &bindings),
                     SetError("failed to bind Qwen3-VL verify graph"));
  const OperatorIterationBinder bind_layer =
      [this, &context](const std::string &variable, const int32_t layer,
                       OperatorGraphBindings *const iteration) {
        return BindLanguageLayer(variable, layer, context, true, iteration);
      };
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"embedding", "language"}, bindings, bind_layer,
                                                   &nodes),
                     false);
  backend::Allocation readback = context_->language_workspaces.sample->allocation();
  readback.size_bytes = static_cast<size_t>(token_count) * sizeof(int32_t);
  OMNI_RETURN_VAL_IF(
      !model_.data().backend->CreateExecutionPlan(
          RuntimeScalarType(), nodes, readback,
          &context_->verify_plans[static_cast<size_t>(token_count)]),
      SetError("failed to prepare Qwen3-VL verify operator graph"));
  return true;
}

bool Qwen3VLExecutor::RunVerifyStep(const std::vector<int32_t> &input_tokens,
                                    std::vector<int32_t> *const predictions,
                                    double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(predictions == nullptr || elapsed_ms == nullptr || context_ == nullptr,
                     SetError("invalid Qwen3-VL verify outputs"));
  const int32_t count = static_cast<int32_t>(input_tokens.size());
  OMNI_RETURN_VAL_IF(count < 2 || count > kMaxVerifyTokens ||
                         state_.used_token_count + count > state_.cache_capacity,
                     SetError("Qwen3-VL verify exceeds context capacity"));
  OMNI_RETURN_VAL_IF(!PrepareVerifyPlan(count), false);
  std::vector<int32_t> positions(static_cast<size_t>(count) * 3U);
  for (int32_t axis = 0; axis < 3; ++axis) {
    for (int32_t index = 0; index < count; ++index) {
      positions[static_cast<size_t>(axis) * count + index] = state_.next_rope_position + index;
    }
  }
  const auto &workspace = context_->language_workspaces;
  OMNI_RETURN_VAL_IF(!workspace.tokens->CopyFromHost(input_tokens.data(),
                                                     static_cast<size_t>(count) * sizeof(int32_t)) ||
                         !workspace.positions->CopyDataFromVector(positions),
                     SetError("failed to upload Qwen3-VL verify inputs"));
  predictions->resize(static_cast<size_t>(count));
  state_.pending_verify_tokens = input_tokens;
  auto &plan = context_->verify_plans[static_cast<size_t>(count)];
  OMNI_RETURN_VAL_IF(
      !plan->Run(static_cast<size_t>(count) * sizeof(int32_t), predictions->data(), elapsed_ms),
      SetError("Qwen3-VL verify operator graph failed"));
  context_->step_time_ms = *elapsed_ms;
  return true;
}

bool Qwen3VLExecutor::CommitVerifyStep(const int32_t accepted_step_count,
                                       const int32_t next_token) {
  OMNI_RETURN_VAL_IF(context_ == nullptr || accepted_step_count <= 0,
                     SetError("invalid Qwen3-VL commit step"));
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
  const auto &workspace = context_->language_workspaces;
  OMNI_RETURN_VAL_IF(
      !workspace.positions->CopyFromHost(positions, sizeof(positions)) ||
          !state_.decode_cache_position->CopyFromHost(&state_.used_token_count,
                                                      sizeof(state_.used_token_count)) ||
          !workspace.sample->CopyFromHost(&next_token, sizeof(next_token)),
      SetError("failed to commit Qwen3-VL speculative state"));
  return true;
}

bool Qwen3VLExecutor::BuildGraph() {
  const GenerationContext context;
  OperatorGraphBindings bindings;
  OMNI_RETURN_VAL_IF(!BuildLanguageBindings(1, true, false, context, &bindings),
                     SetError("failed to bind Qwen3-VL decode graph"));
  const OperatorIterationBinder bind_layer =
      [this, &context](const std::string &variable, const int32_t layer,
                       OperatorGraphBindings *const iteration) {
        return BindLanguageLayer(variable, layer, context, true, iteration);
      };
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"embedding", "language", "decode"}, bindings,
                                                   bind_layer, &nodes),
                     false);
  backend::Allocation readback = context_->language_workspaces.sample->allocation();
  readback.size_bytes = sizeof(int32_t);
  OMNI_RETURN_VAL_IF(!model_.data().backend->CreateExecutionPlan(
                         RuntimeScalarType(), nodes, readback, &context_->decode_plan),
                     SetError("failed to prepare Qwen3-VL decode operator graph"));
  return true;
}

bool Qwen3VLExecutor::RunVision(const GenerationRequest &request, GenerationContext *const context,
                                GenerationResult *const result) {
  OMNI_RETURN_VAL_IF(context == nullptr || result == nullptr, SetError("vision outputs are null"));
  if (request.image_path.empty()) {
    return true;
  }
  if (request.enable_prefix_cache && request.image_path == state_.cached_image_path &&
      state_.cached_vision_features.embedding != nullptr) {
    context->vision_features = state_.cached_vision_features;
    result->vision_time_ms = 0.0;
    result->is_vision_cache_hit = true;
    result->input_image_size = context->vision_features.input_image_size;
    result->resized_image_size = context->vision_features.resized_image_size;
    return true;
  }
  std::vector<uint8_t> pixels;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  ImagePatchGrid grid;
  const auto &config = model_.data().vision_config;
  const int32_t max_vision_tokens = std::min(3072, std::max(64, state_.cache_capacity / 2));
  OMNI_RETURN_VAL_IF(
      !ImagePreprocessor::LoadImage(request.image_path, &pixels, &width_pixels, &height_pixels) ||
          !ImagePreprocessor::MakeBoundedGrid(width_pixels, height_pixels, config.patch_size,
                                              config.merge_size, max_vision_tokens, &grid),
      SetError("failed to prepare Qwen3-VL image"));
  const int32_t target_width = grid.width_patches * config.patch_size;
  const int32_t target_height = grid.height_patches * config.patch_size;
  if (pixels.size() > context_->vision_workspaces.source->size_bytes()) {
    std::vector<uint8_t> resized;
    OMNI_RETURN_VAL_IF(
        !ImagePreprocessor::ResizeRgbBilinear(pixels, width_pixels, height_pixels, target_width,
                                              target_height, &resized),
        SetError("failed to downsample oversized Qwen3-VL image"));
    pixels = std::move(resized);
    width_pixels = target_width;
    height_pixels = target_height;
  }
  OMNI_RETURN_VAL_IF(grid.merged_token_count > state_.cache_capacity,
                     SetError("Qwen3-VL image exceeds workspace capacity"));
  const auto &workspace = context_->vision_workspaces;
  OperatorGraphBindings bindings =
      MakeOperatorGraphBindings([this](const std::string &name) { return View(name); });
  bindings.values = {{"source", workspace.source->view()},
                     {"patches", workspace.patches->view()},
                     {"patch_embedding", workspace.patch_embedding->view()},
                     {"hidden", workspace.hidden->view()},
                     {"residual", workspace.residual->view()},
                     {"normalized", workspace.normalized->view()},
                     {"qkv", workspace.qkv->view()},
                     {"query", workspace.query->view()},
                     {"key", workspace.key->view()},
                     {"value", workspace.value->view()},
                     {"attention", workspace.attention->view()},
                     {"projected", workspace.projected->view()},
                     {"feed_forward", workspace.feed_forward->view()},
                     {"embedding", workspace.embedding->view()},
                     {"projector_first_weight", View("mm.0.weight")},
                     {"projector_first_bias", View("mm.0.bias")},
                     {"projector_second_weight", View("mm.2.weight")},
                     {"projector_second_bias", View("mm.2.bias")}};
  OMNI_RETURN_VAL_IF(
      !qwen3::BindVisionDimensions(config, grid, width_pixels, height_pixels, &bindings), false);
  const OperatorIterationBinder bind_layer =
      [this, &config, &workspace](const std::string &variable, const int32_t layer,
                                  OperatorGraphBindings *const iteration) {
        OMNI_RETURN_VAL_IF(iteration == nullptr, false);
        if (variable != "vision_layer") {
          return true;
        }
        const auto found =
            std::find(config.deepstack_layers.begin(), config.deepstack_layers.end(), layer);
        const bool has_deepstack = found != config.deepstack_layers.end();
        iteration->values["has_deepstack"] = has_deepstack;
        if (has_deepstack) {
          const size_t index =
              static_cast<size_t>(std::distance(config.deepstack_layers.begin(), found));
          iteration->values["embedding"] = workspace.deepstack[index]->view();
          const std::string prefix = "v.deepstack." + std::to_string(layer) + ".";
          iteration->values["projector_first_weight"] = View(prefix + "fc1.weight");
          iteration->values["projector_first_bias"] = View(prefix + "fc1.bias");
          iteration->values["projector_second_weight"] = View(prefix + "fc2.weight");
          iteration->values["projector_second_bias"] = View(prefix + "fc2.bias");
        }
        return true;
      };
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"vision"}, bindings, bind_layer, &nodes),
                     false);
  OMNI_RETURN_VAL_IF(!context_->vision_graph.Prepare("qwen3_vl/vision", model_.data().backend,
                                                     RuntimeScalarType(), nodes),
                     SetError(context_->vision_graph.error_message()));
  OMNI_RETURN_VAL_IF(
      !context_->compute_timer.Start() ||
          !workspace.source->CopyFromHost(pixels.data(), pixels.size()) ||
          !context_->vision_graph.Run() || !context_->compute_timer.Stop(&context_->step_time_ms),
      SetError("Qwen3-VL vision operator graph failed: " + context_->vision_graph.error_message()));
  auto &features = context->vision_features;
  features.embedding = workspace.embedding;
  features.deepstack_embeddings = workspace.deepstack;
  features.token_count = grid.merged_token_count;
  features.merged_grid_height = grid.height_patches / config.merge_size;
  features.merged_grid_width = grid.width_patches / config.merge_size;
  features.input_image_size = {.width_pixels = width_pixels, .height_pixels = height_pixels};
  features.resized_image_size = {.width_pixels = grid.width_patches * config.patch_size,
                                 .height_pixels = grid.height_patches * config.patch_size};
  state_.cached_image_path = request.image_path;
  state_.cached_vision_features = features;
  result->vision_time_ms = context_->step_time_ms;
  result->input_image_size = features.input_image_size;
  result->resized_image_size = features.resized_image_size;
  return true;
}

} // namespace qwen3_vl
} // namespace inference
} // namespace omni_runtime

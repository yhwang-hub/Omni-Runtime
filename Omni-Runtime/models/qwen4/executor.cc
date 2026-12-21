#include "Omni-Runtime/models/qwen4/executor.h"
#include "Omni-Runtime/models/qwen4/model.h"

#include <algorithm>
#include <utility>

#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.h"
#include "Omni-Runtime/inference/common/logits_eval/logits_eval.h"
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
  context_.prefill_plan_512.reset();
  context_.prefill_embedding_512.clear();
  for (auto &plan : context_.verify_plans) {
    plan.reset();
  }
  context_.vision_plan_cache.clear();
  context_.vision_seen_keys.clear();
  context_.dflash2.reset();
  context_.timer.reset();
  context_.buffers.clear();
  state_.layers.clear();
  state_.recurrent_state_arena.reset();
  state_.backup_recurrent_state_arena.reset();
  state_.checkpoints.clear();
  state_.cached_image_path.clear();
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
  if (const auto *const logits_req = std::get_if<LogitsEvalRequest>(&request)) {
    auto *const logits_out = std::get_if<LogitsEvalResult>(result);
    OMNI_RETURN_VAL_IF(logits_out == nullptr,
                       SetError("Qwen4 logits evaluation requires LogitsEvalResult"));
    return EvaluateLogits(*logits_req, logits_out);
  }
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
  const bool is_stochastic = effective_request.IsStochasticSampling();
  const bool use_gpu_sampler =
      is_stochastic && context_.backend->kind() == backend::BackendKind::kCuda;
  state_.is_stochastic_sampling = use_gpu_sampler;
  if (is_stochastic && !use_gpu_sampler) {
    effective_request.is_speculative_enabled = false;
  }
  SamplingConfig sampling_config;
  sampling_config.temperature = effective_request.temperature;
  sampling_config.top_p = effective_request.top_p;
  sampling_config.top_k = effective_request.top_k;
  sampling_config.presence_penalty = effective_request.presence_penalty;
  const uint64_t resolved_seed =
      effective_request.seed != 0U ? effective_request.seed : std::random_device{}();
  if (use_gpu_sampler) {
    OMNI_RETURN_VAL_IF(!PrepareGpuSampling(sampling_config, resolved_seed), false);
  }
  OMNI_RETURN_VAL_IF(
      !Prefill(effective_request, prompt, &first_token, output),
      SetError(error_message().empty() ? graph_config_.error_message() : error_message()));

  std::vector<uint8_t> present_tokens;
  std::vector<float> logits_host;
  std::mt19937_64 rng(resolved_seed);
  if (use_gpu_sampler) {
    OMNI_RETURN_VAL_IF(!SampleTokensOnGpu(1, nullptr, &first_token) ||
                           !MarkPresentTokenOnGpu(first_token),
                       false);
    state_.pending_token_id = first_token;
  } else if (is_stochastic) {
    present_tokens.assign(static_cast<size_t>(model_.model_config().vocabulary_size), 0U);
    OMNI_RETURN_VAL_IF(
        !SamplePendingTokenFromLogits(sampling_config, &present_tokens, &logits_host, &rng,
                                      &first_token),
        false);
  }

  const AutoregressiveRunner::DecodeStep decode_step =
      [this, is_stochastic, use_gpu_sampler, sampling_config, &present_tokens, &logits_host, &rng](
          int32_t *const token, double *const elapsed_ms) {
        OMNI_RETURN_VAL_IF(!RunDecodeStep(token, elapsed_ms), false);
        if (is_stochastic && !use_gpu_sampler) {
          OMNI_RETURN_VAL_IF(
              !SamplePendingTokenFromLogits(sampling_config, &present_tokens, &logits_host, &rng,
                                            token),
              false);
        }
        return true;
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

bool Qwen4Executor::EvaluateLogits(const LogitsEvalRequest &request,
                                   LogitsEvalResult *const output) {
  ClearError();
  OMNI_RETURN_VAL_IF(output == nullptr, SetError("logits evaluation output is null"));
  OMNI_RETURN_VAL_IF(context_.decode_plan == nullptr || model_.processor().tokenizer() == nullptr,
                     SetError("Qwen4 model is not initialized"));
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
  state_.is_stochastic_sampling = false;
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
    state_.pending_token_id = input_token;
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

bool Qwen4Executor::AdvancePleHistory(const int32_t *const consumed_tokens, const int32_t count) {
  OMNI_RETURN_VAL_IF(consumed_tokens == nullptr || count <= 0,
                     SetError("invalid PLE history advance arguments"));
  const int32_t hist_len = static_cast<int32_t>(state_.ple_history_host.size());
  if (hist_len <= 0) {
    return true;
  }
  std::vector<int32_t> next_hist(static_cast<size_t>(hist_len), 0);
  const int32_t total = hist_len + count;
  for (int32_t i = 0; i < hist_len; ++i) {
    const int32_t src = total - hist_len + i;
    next_hist[static_cast<size_t>(i)] =
        src < hist_len ? state_.ple_history_host[static_cast<size_t>(src)]
                       : consumed_tokens[static_cast<size_t>(src - hist_len)];
  }
  state_.ple_history_host = std::move(next_hist);
  OMNI_RETURN_VAL_IF(
      !context_.buffers.at("ple_history")->CopyDataFromVector(state_.ple_history_host),
      SetError("failed to sync PLE n-gram history to device"));
  return true;
}

bool Qwen4Executor::PrepareGpuSampling(const SamplingConfig &sampling_config, const uint64_t seed) {
  state_.sampling_config = sampling_config;
  const float params[2] = {sampling_config.temperature, sampling_config.top_p};
  const int32_t zero_step = 0;
  OMNI_RETURN_VAL_IF(
      !context_.buffers.at("sampling_params")->CopyFromHost(params, sizeof(params)) ||
          !context_.buffers.at("sampling_seed")->CopyFromHost(&seed, sizeof(seed)) ||
          !context_.buffers.at("sampling_step")->CopyFromHost(&zero_step, sizeof(zero_step)),
      SetError("failed to upload GPU sampling parameters"));
  if (sampling_config.presence_penalty > 0.0F) {
    state_.present_tokens_host.assign(
        static_cast<size_t>(model_.model_config().vocabulary_size), 0U);
    OMNI_RETURN_VAL_IF(!context_.buffers.at("present_tokens")->Fill(0U),
                       SetError("failed to reset GPU present_tokens buffer"));
  } else {
    state_.present_tokens_host.clear();
  }
  return true;
}

bool Qwen4Executor::MarkPresentTokenOnGpu(const int32_t token_id) {
  if (!state_.is_stochastic_sampling || state_.sampling_config.presence_penalty <= 0.0F ||
      token_id < 0 || static_cast<size_t>(token_id) >= state_.present_tokens_host.size()) {
    return true;
  }
  if (state_.present_tokens_host[static_cast<size_t>(token_id)] != 0U) {
    return true;
  }
  state_.present_tokens_host[static_cast<size_t>(token_id)] = 1U;
  const uint8_t one = 1U;
  const auto slot = memory::Buffer::CreateDeviceBufferView(
      context_.buffers.at("present_tokens"), static_cast<size_t>(token_id), 1U);
  OMNI_RETURN_VAL_IF(slot == nullptr || !slot->CopyFromHost(&one, 1U),
                     SetError("failed to mark present token on GPU"));
  return true;
}

bool Qwen4Executor::SampleTokensOnGpu(const int32_t rows, const int32_t *const draft_tokens,
                                      int32_t *const sampled_tokens) {
  OMNI_RETURN_VAL_IF(rows <= 0 || rows > kMaxVerifyTokens || sampled_tokens == nullptr,
                     SetError("invalid GPU sampling row count"));
  backend::DeviceView draft_view{};
  if (draft_tokens != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.buffers.at("sampling_draft_tokens")
                            ->CopyFromHost(draft_tokens, static_cast<size_t>(rows) * sizeof(int32_t)),
                       SetError("failed to upload speculative draft tokens for GPU sampling"));
    draft_view = View("sampling_draft_tokens").Slice(0U, static_cast<size_t>(rows) * sizeof(int32_t));
  }
  const int32_t vocab_size = model_.model_config().vocabulary_size;
  const size_t scalar_bytes = backend::ElementBytes(ComputeType());
  const backend::DeviceView logits_view =
      View("logits").Slice(0U, static_cast<size_t>(rows) * vocab_size * scalar_bytes);
  const backend::DeviceView sample_view =
      View("sample").Slice(0U, static_cast<size_t>(rows) * sizeof(int32_t));
  const backend::DeviceView present_view =
      state_.sampling_config.presence_penalty > 0.0F ? View("present_tokens")
                                                     : backend::DeviceView{};
  const backend::MaskedTopPSample op{
      .logits = logits_view,
      .rows = rows,
      .columns = vocab_size,
      .masked_eos_id = -1,
      .mask_start_0 = 0,
      .mask_end_0 = 0,
      .mask_start_1 = 0,
      .mask_end_1 = 0,
      .sampling_params = View("sampling_params"),
      .seed_buffer = View("sampling_seed"),
      .suffix_step = View("sampling_step"),
      .positions = backend::DeviceView{},
      .output = sample_view,
      .top_k = state_.sampling_config.top_k,
      .presence_penalty = state_.sampling_config.presence_penalty,
      .present_tokens = present_view,
      .draft_tokens = draft_view,
  };
  OMNI_RETURN_VAL_IF(
      !context_.backend->Compute(ComputeType(), op) ||
          !context_.buffers.at("sample")->CopyToHost(static_cast<size_t>(rows) * sizeof(int32_t),
                                                     sampled_tokens),
      SetError("GPU MaskedTopPSample execution failed"));
  return true;
}

bool Qwen4Executor::RunDecodeStep(int32_t *const token, double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(token == nullptr || elapsed_ms == nullptr || context_.decode_plan == nullptr ||
                         !context_.decode_plan->Run(sizeof(*token), token, elapsed_ms),
                     SetError("resident qwen4 decode graph execution failed"));
  if (state_.is_stochastic_sampling) {
    OMNI_RETURN_VAL_IF(!SampleTokensOnGpu(1, nullptr, token) || !MarkPresentTokenOnGpu(*token),
                       false);
  }
  if (state_.pending_token_id >= 0) {
    const int32_t consumed = state_.pending_token_id;
    OMNI_RETURN_VAL_IF(!AdvancePleHistory(&consumed, 1), false);
    state_.cached_tokens.push_back(consumed);
  }
  if (context_.dflash2 != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dflash2->AppendContext(View("tapped_hidden"), 1),
                       SetError(context_.dflash2->error_message()));
  }
  state_.pending_token_id = *token;
  ++state_.used_token_count;
  ++state_.next_rope_position;
  return true;
}

bool Qwen4Executor::SamplePendingTokenFromLogits(const SamplingConfig &sampling_config,
                                                 std::vector<uint8_t> *const present_tokens,
                                                 std::vector<float> *const logits_host,
                                                 std::mt19937_64 *const rng,
                                                 int32_t *const token) {
  OMNI_RETURN_VAL_IF(present_tokens == nullptr || logits_host == nullptr || rng == nullptr ||
                         token == nullptr,
                     SetError("sampling outputs are null"));
  const int32_t vocab_size = model_.model_config().vocabulary_size;
  std::string copy_error;
  OMNI_RETURN_VAL_IF(!CopyLogitsBufferToFloat32(*context_.buffers.at("logits"), ComputeType(), 1,
                                                vocab_size, logits_host, &copy_error),
                     SetError(copy_error));
  const TokenSampler sampler;
  int32_t sampled_token = -1;
  OMNI_RETURN_VAL_IF(!sampler.Sample(logits_host->data(), static_cast<size_t>(vocab_size),
                                     sampling_config, *present_tokens, rng, &sampled_token),
                     SetError("stochastic token sampling failed"));
  OMNI_RETURN_VAL_IF(
      !context_.buffers.at("sample")->CopyFromHost(&sampled_token, sizeof(sampled_token)),
      SetError("failed to upload sampled token to device"));
  if (sampled_token >= 0 && static_cast<size_t>(sampled_token) < present_tokens->size()) {
    (*present_tokens)[static_cast<size_t>(sampled_token)] = 1U;
  }
  state_.pending_token_id = sampled_token;
  *token = sampled_token;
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
  OMNI_RETURN_VAL_IF(
      state_.recurrent_state_arena == nullptr || state_.backup_recurrent_state_arena == nullptr ||
          !state_.backup_recurrent_state_arena->CopyFromBuffer(*state_.recurrent_state_arena),
      SetError("failed to backup Qwen4 recurrent state arena"));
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
  OMNI_RETURN_VAL_IF(
      state_.recurrent_state_arena == nullptr || state_.backup_recurrent_state_arena == nullptr ||
          !state_.recurrent_state_arena->CopyFromBuffer(*state_.backup_recurrent_state_arena),
      SetError("failed to restore Qwen4 recurrent state arena"));
  OMNI_RETURN_VAL_IF(!PrepareReplayPlan(step_count), false);
  // Upload compact [3, step_count] positions matching QsaIndexCompress's token_count stride.
  std::vector<int32_t> replay_positions(static_cast<size_t>(step_count) * 3U);
  for (int32_t axis = 0; axis < 3; ++axis) {
    for (int32_t index = 0; index < step_count; ++index) {
      replay_positions[static_cast<size_t>(axis) * step_count + index] =
          state_.next_rope_position + index;
    }
  }
  OMNI_RETURN_VAL_IF(!context_.buffers.at("positions")->CopyDataFromVector(replay_positions),
                     SetError("failed to upload Qwen4 replay positions"));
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
  if (state_.is_stochastic_sampling) {
    std::array<int32_t, kMaxVerifyTokens> verify_drafts{};
    for (int32_t i = 0; i + 1 < count; ++i) {
      verify_drafts[static_cast<size_t>(i)] = input_tokens[static_cast<size_t>(i + 1)];
    }
    verify_drafts[static_cast<size_t>(count - 1)] = -1;
    OMNI_RETURN_VAL_IF(!SampleTokensOnGpu(count, verify_drafts.data(), predictions->data()), false);
  }
  return true;
}

bool Qwen4Executor::CommitVerifyStep(const int32_t accepted_step_count, const int32_t next_token) {
  OMNI_RETURN_VAL_IF(accepted_step_count <= 0 || accepted_step_count > state_.last_verify_count,
                     SetError("invalid verify commit count"));
  if (accepted_step_count < state_.last_verify_count) {
    OMNI_RETURN_VAL_IF(!ReplayRecurrentStates(accepted_step_count), false);
  }
  OMNI_RETURN_VAL_IF(
      !AdvancePleHistory(state_.pending_verify_tokens.data(), accepted_step_count), false);
  for (int32_t i = 0; i < accepted_step_count &&
                      i < static_cast<int32_t>(state_.pending_verify_tokens.size());
       ++i) {
    const int32_t tok = state_.pending_verify_tokens[static_cast<size_t>(i)];
    state_.cached_tokens.push_back(tok);
    OMNI_RETURN_VAL_IF(!MarkPresentTokenOnGpu(tok), false);
  }
  OMNI_RETURN_VAL_IF(!MarkPresentTokenOnGpu(next_token), false);
  if (context_.dflash2 != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dflash2->AppendContext(View("tapped_hidden"), accepted_step_count),
                       SetError(context_.dflash2->error_message()));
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

bool Qwen4Executor::SavePrefixCheckpoint(const std::vector<int32_t> &tokens,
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
  checkpoint.ple_history = state_.ple_history_host;
  size_t ignored_bytes = 0U;
  OMNI_RETURN_VAL_IF(
      state_.recurrent_state_arena == nullptr ||
          !memory::AllocateDeviceBuffer(context_.backend,
                                        state_.recurrent_state_arena->size_bytes(), &ignored_bytes,
                                        &checkpoint.recurrent_state_snapshot) ||
          !checkpoint.recurrent_state_snapshot->CopyFromBuffer(*state_.recurrent_state_arena),
      SetError("failed to save Qwen4 prefix checkpoint arena"));
  if (context_.dflash2 != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dflash2->SaveState(&checkpoint.dflash2_snapshot),
                       SetError("failed to save DFlash2 prefix checkpoint"));
    checkpoint.has_dflash2 = true;
  }
  state_.checkpoints.push_back(std::move(checkpoint));
  return true;
}

bool Qwen4Executor::RestorePrefixCheckpoint(const PrefixCheckpoint &checkpoint) {
  OMNI_RETURN_VAL_IF(
      state_.recurrent_state_arena == nullptr || checkpoint.recurrent_state_snapshot == nullptr ||
          !state_.recurrent_state_arena->CopyFromBuffer(*checkpoint.recurrent_state_snapshot),
      SetError("failed to restore Qwen4 prefix checkpoint arena"));
  state_.ple_history_host = checkpoint.ple_history;
  OMNI_RETURN_VAL_IF(
      !context_.buffers.at("ple_history")->CopyDataFromVector(state_.ple_history_host),
      SetError("failed to restore Qwen4 PLE history"));
  if (context_.dflash2 != nullptr && checkpoint.has_dflash2) {
    OMNI_RETURN_VAL_IF(!context_.dflash2->RestoreState(checkpoint.dflash2_snapshot),
                       SetError(context_.dflash2->error_message()));
  }
  state_.used_token_count = static_cast<int32_t>(checkpoint.tokens.size());
  state_.next_rope_position = checkpoint.next_rope_position;
  state_.cached_tokens = checkpoint.tokens;
  state_.pending_token_id = -1;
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
      const PrefixCheckpoint *best_checkpoint = nullptr;
      for (const PrefixCheckpoint &checkpoint : state_.checkpoints) {
        if (is_strict_prefix(checkpoint.tokens, checkpoint.image_path) &&
            (best_checkpoint == nullptr || checkpoint.tokens.size() > best_checkpoint->tokens.size())) {
          best_checkpoint = &checkpoint;
        }
      }
      if (best_checkpoint != nullptr) {
        OMNI_RETURN_VAL_IF(!RestorePrefixCheckpoint(*best_checkpoint), false);
        start = state_.used_token_count;
      } else {
        OMNI_RETURN_VAL_IF(!ResetState(), false);
      }
    }
  } else {
    OMNI_RETURN_VAL_IF(!ResetState(), false);
  }

  const int32_t dflash2_window_start =
      context_.dflash2 != nullptr ? std::max(start, total - context_.dflash2->sliding_window())
                                  : total;

  for (int32_t first = start; first < total;) {
    int32_t segment_end = total;
    if (prompt.image_offset > first) {
      segment_end = prompt.image_offset;
    } else if (prompt.image_offset >= 0 && first < prompt.image_offset + prompt.image_tokens) {
      segment_end = prompt.image_offset + prompt.image_tokens;
    }
    const int32_t count = std::min(kPrefillBatchTokens, segment_end - first);
    OMNI_RETURN_VAL_IF(count <= 0, SetError("invalid multimodal prefill segment"));
    std::unique_ptr<backend::ExecutionPlan> dynamic_plan;
    std::vector<backend::ComputeNode> dynamic_embedding;
    backend::ExecutionPlan *active_plan = nullptr;
    const std::vector<backend::ComputeNode> *active_embedding = nullptr;
    const bool use_resident_512 = (count == kPrefillBatchTokens);
    if (use_resident_512) {
      if (context_.prefill_plan_512 == nullptr) {
        std::vector<backend::ComputeNode> nodes;
        context_.prefill_embedding_512.clear();
        OMNI_RETURN_VAL_IF(!MakeLanguageNodes(kPrefillBatchTokens, -1, false, false,
                                              &context_.prefill_embedding_512, &nodes),
                           false);
        backend::Allocation readback = context_.buffers.at("sample")->allocation();
        readback.size_bytes = sizeof(int32_t);
        OMNI_RETURN_VAL_IF(!context_.backend->CreateExecutionPlan(
                               ComputeType(), nodes, readback, &context_.prefill_plan_512),
                           SetError("failed to prepare resident qwen4 prefill-512 graph"));
      }
      active_plan = context_.prefill_plan_512.get();
      active_embedding = &context_.prefill_embedding_512;
    } else {
      std::vector<backend::ComputeNode> nodes;
      OMNI_RETURN_VAL_IF(!MakeLanguageNodes(count, first, false, false, &dynamic_embedding, &nodes),
                         false);
      backend::Allocation readback = context_.buffers.at("sample")->allocation();
      readback.size_bytes = sizeof(int32_t);
      OMNI_RETURN_VAL_IF(
          !context_.backend->CreateExecutionPlan(ComputeType(), nodes, readback, &dynamic_plan),
          SetError("failed to prepare qwen4 prefill graph"));
      active_plan = dynamic_plan.get();
      active_embedding = &dynamic_embedding;
    }
    std::vector<int32_t> positions(static_cast<size_t>(count) * 3U);
    for (int32_t axis = 0; axis < 3; ++axis) {
      std::copy_n(prompt.positions.begin() + static_cast<size_t>(axis) * total + first, count,
                  positions.begin() + static_cast<size_t>(axis) * count);
    }
    OMNI_RETURN_VAL_IF(
        !context_.timer->Start() ||
            (use_resident_512 &&
             !context_.buffers.at("cache_position")->CopyFromHost(&first, sizeof(first))) ||
            !context_.buffers.at("tokens")->CopyFromHost(prompt.tokens.data() + first,
                                                         count * sizeof(int32_t)) ||
            !context_.buffers.at("positions")->CopyDataFromVector(positions),
        SetError("failed to upload prefill inputs"));
    for (const auto &node : *active_embedding) {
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
    OMNI_RETURN_VAL_IF(!active_plan->Run(sizeof(*next_token), next_token, &graph_ms) ||
                           !context_.timer->Stop(&elapsed_ms),
                       SetError("qwen4 prefill execution failed"));
    OMNI_RETURN_VAL_IF(!AdvancePleHistory(prompt.tokens.data() + first, count), false);
    if (context_.dflash2 != nullptr) {
      const int32_t chunk_end = first + count;
      if (chunk_end <= dflash2_window_start) {
        OMNI_RETURN_VAL_IF(!context_.dflash2->AdvanceRingPositionOnly(count),
                           SetError(context_.dflash2->error_message()));
      } else if (first < dflash2_window_start) {
        const int32_t skip = dflash2_window_start - first;
        const int32_t keep = count - skip;
        const size_t row_bytes =
            static_cast<size_t>(context_.dflash2->tap_concat_dim()) * sizeof(uint16_t);
        const backend::DeviceView sliced_tap =
            View("tapped_hidden")
                .Slice(static_cast<size_t>(skip) * row_bytes, static_cast<size_t>(keep) * row_bytes);
        OMNI_RETURN_VAL_IF(!context_.dflash2->AdvanceRingPositionOnly(skip) ||
                               !context_.dflash2->AppendContext(sliced_tap, keep),
                           SetError(context_.dflash2->error_message()));
      } else {
        OMNI_RETURN_VAL_IF(!context_.dflash2->AppendContext(View("tapped_hidden"), count),
                           SetError(context_.dflash2->error_message()));
      }
    }
    result->prefill_time_ms += elapsed_ms;
    first += count;
  }
  state_.used_token_count = total;
  state_.next_rope_position = prompt.next_position;
  state_.cached_tokens = prompt.tokens;
  state_.pending_token_id = *next_token;
  if (request.enable_prefix_cache) {
    OMNI_RETURN_VAL_IF(!SavePrefixCheckpoint(prompt.tokens, request.image_path, prompt.next_position),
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

bool Qwen4Executor::EncodeImage(const GenerationRequest &request, qwen3::Prompt *const prompt,
                                GenerationResult *const result) {
  OMNI_RETURN_VAL_IF(prompt == nullptr || result == nullptr, SetError("vision output is null"));
  if (request.image_path.empty()) {
    return true;
  }
  if (request.enable_prefix_cache && !state_.cached_image_path.empty() &&
      state_.cached_image_path == request.image_path && state_.cached_image_tokens > 0) {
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
      std::min(kDefaultMaxVisionMergedTokens, std::max(64, model_.config().max_context_tokens() / 2));
  OMNI_RETURN_VAL_IF(
      !ImagePreprocessor::LoadImage(request.image_path, false, &pixels, &width_pixels,
                                    &height_pixels) ||
          !ImagePreprocessor::MakeBoundedGrid(width_pixels, height_pixels, v.patch_size,
                                              v.merge_size, max_vision_tokens, &grid),
      SetError("cannot prepare input image"));
  const ImageSize original_size = {.width_pixels = width_pixels, .height_pixels = height_pixels};
  const int32_t target_width = grid.width_patches * v.patch_size;
  const int32_t target_height = grid.height_patches * v.patch_size;
  if (pixels.size() > context_.buffers.at("vision_source")->size_bytes()) {
    std::vector<uint8_t> resized;
    OMNI_RETURN_VAL_IF(
        !ImagePreprocessor::ResizeRgbBicubic(pixels, width_pixels, height_pixels, target_width,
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
  backend::ExecutionPlan *active_plan = nullptr;
  for (auto it = context_.vision_plan_cache.begin(); it != context_.vision_plan_cache.end(); ++it) {
    if (it->key == key) {
      VisionPlanEntry hit = std::move(*it);
      context_.vision_plan_cache.erase(it);
      context_.vision_plan_cache.push_back(std::move(hit));
      active_plan = context_.vision_plan_cache.back().plan.get();
      break;
    }
  }
  std::vector<backend::ComputeNode> direct_nodes;
  if (active_plan == nullptr) {
    auto bindings = Bindings();
    OMNI_RETURN_VAL_IF(
        !qwen3::BindVisionDimensions(v, grid, width_pixels, height_pixels, &bindings), false);
    std::vector<backend::ComputeNode> nodes;
    OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"vision"}, bindings, {}, &nodes), false);
    const auto seen_it =
        std::find(context_.vision_seen_keys.begin(), context_.vision_seen_keys.end(), key);
    if (seen_it == context_.vision_seen_keys.end()) {
      // First-seen resolution: run directly without paying CUDA Graph capture overhead.
      if (context_.vision_seen_keys.size() >= kMaxVisionSeenKeys) {
        context_.vision_seen_keys.erase(context_.vision_seen_keys.begin());
      }
      context_.vision_seen_keys.push_back(key);
      direct_nodes = std::move(nodes);
    } else {
      // Repeated resolution (>= 2nd hit): promote to a resident CUDA Graph.
      const auto readback = memory::Buffer::CreateDeviceBufferView(
          context_.buffers.at("image_embedding"), 0U, backend::ElementBytes(ComputeType()));
      std::unique_ptr<backend::ExecutionPlan> new_plan;
      OMNI_RETURN_VAL_IF(
          readback == nullptr ||
              !context_.backend->CreateExecutionPlan(ComputeType(), nodes, readback->allocation(),
                                                     &new_plan),
          SetError("failed to prepare qwen4 vision graph"));
      if (context_.vision_plan_cache.size() >= kMaxVisionPlanCacheEntries) {
        context_.vision_plan_cache.erase(context_.vision_plan_cache.begin());
      }
      active_plan = new_plan.get();
      context_.vision_plan_cache.push_back(VisionPlanEntry{.key = key, .plan = std::move(new_plan)});
    }
  }
  uint32_t sentinel = 0U;
  double graph_ms = 0.0;
  double elapsed_ms = 0.0;
  OMNI_RETURN_VAL_IF(!context_.timer->Start() ||
                         !context_.buffers.at("vision_source")->CopyDataFromVector(pixels),
                     SetError("qwen4 vision input upload failed"));
  if (active_plan != nullptr) {
    OMNI_RETURN_VAL_IF(!active_plan->Run(backend::ElementBytes(ComputeType()), &sentinel,
                                         &graph_ms),
                       SetError("qwen4 vision execution failed"));
  } else {
    for (const auto &node : direct_nodes) {
      OMNI_RETURN_VAL_IF(!context_.backend->Compute(ComputeType(), node.operation),
                         SetError("qwen4 direct vision execution failed"));
    }
  }
  OMNI_RETURN_VAL_IF(!context_.timer->Stop(&elapsed_ms),
                     SetError("qwen4 vision timer synchronization failed"));
  prompt->image_tokens = grid.merged_token_count;
  prompt->image_grid_height = grid.height_patches / v.merge_size;
  prompt->image_grid_width = grid.width_patches / v.merge_size;
  result->vision_time_ms = elapsed_ms;
  result->is_vision_cache_hit = false;
  result->input_image_size = original_size;
  result->resized_image_size = {.width_pixels = target_width, .height_pixels = target_height};
  state_.cached_image_path = request.image_path;
  state_.cached_image_tokens = prompt->image_tokens;
  state_.cached_image_grid_height = prompt->image_grid_height;
  state_.cached_image_grid_width = prompt->image_grid_width;
  state_.cached_input_image_size = result->input_image_size;
  state_.cached_resized_image_size = result->resized_image_size;
  return true;
}

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime

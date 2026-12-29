#include "Omni-Runtime/models/pi05/executor.h"

#include <chrono>
#include <cstring>
#include <random>
#include <utility>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace pi05 {
namespace {

uint16_t FloatToBFloat16(const float value) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(uint32_t));
  const uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<uint16_t>((bits + rounding) >> 16U);
}

float BFloat16ToFloat(const uint16_t bf16) {
  const uint32_t bits = static_cast<uint32_t>(bf16) << 16U;
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(float));
  return value;
}

uint16_t FloatToFloat16(const float value) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(uint32_t));
  const uint32_t sign = (bits >> 16U) & 0x8000U;
  const int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  const uint32_t mant = bits & 0x7FFFFFU;
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | (mant >> 13U));
}

float Float16ToFloat(const uint16_t fp16) {
  const uint32_t sign = (static_cast<uint32_t>(fp16) & 0x8000U) << 16U;
  const uint32_t exp = (static_cast<uint32_t>(fp16) >> 10U) & 0x1FU;
  const uint32_t mant = static_cast<uint32_t>(fp16) & 0x3FFU;
  uint32_t bits = 0U;
  if (exp == 0U) {
    bits = sign;
  } else if (exp == 31U) {
    bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  }
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(float));
  return value;
}

double ElapsedMs(const std::chrono::steady_clock::time_point start_time) {
  const auto end_time = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(end_time - start_time).count();
}

} // namespace

Pi05Executor::Pi05Executor(const Pi05Model &model) : model_(model) {
}

Pi05Executor::~Pi05Executor() {
  if (context_ != nullptr) {
    // Destroy execution plans before the workspaces/KV buffers they reference.
    context_->expert_plans.clear();
    context_->prefix_plans.clear();
    context_->vision_plans.clear();
    context_->custom_adarms_tables.clear();
    context_.reset();
  }
}

size_t Pi05Executor::RuntimeElementSize() const {
  return model_.compute_scalar_type() == backend::ScalarType::kFloat32 ? sizeof(float)
                                                                       : sizeof(uint16_t);
}

bool Pi05Executor::Init() {
  ClearError();
  OMNI_RETURN_VAL_IF(is_initialized_, SetError("Pi05Executor is already initialized"));
  OMNI_RETURN_VAL_IF(model_.backend() == nullptr || model_.tokenizer() == nullptr,
                     SetError("Pi05Model is not loaded"));

  processor_ = std::make_unique<Pi05Processor>(model_.model_config(), model_.tokenizer(),
                                               model_.bos_token_id(), model_.add_bos_token());
  OMNI_RETURN_VAL_IF(!AllocateContext(), false);
  is_initialized_ = true;
  return true;
}

bool Pi05Executor::AllocateContext() {
  auto ctx = std::make_unique<ExecutionContext>();
  const std::shared_ptr<backend::Backend> &be = model_.backend();
  const Pi05ModelConfig &cfg = model_.model_config();
  const Pi05VisionConfig &v = cfg.vision;
  const Pi05TransformerConfig &lm = cfg.vlm;
  const Pi05TransformerConfig &ex = cfg.expert;
  const size_t elem = RuntimeElementSize();

  const int32_t max_v_tokens = v.num_positions * kMaxSupportedCameras;
  const int32_t patch_dim = v.patch_size_pixels * v.patch_size_pixels * 3;
  const int32_t max_prefix = max_v_tokens + cfg.tokenizer_max_length;
  const int32_t cache_cap =
      std::max(model_.runtime_config().max_context_tokens(), max_prefix + cfg.action_horizon);

  auto alloc = [&be](const size_t bytes) -> memory::BufferPtr {
    return memory::Buffer::CreateDeviceBuffer<uint8_t>(be, std::max<size_t>(bytes, 16U));
  };
  ctx->sync_sentinel = memory::Buffer::CreateDeviceBuffer<int32_t>(be, 1U);
  OMNI_RETURN_VAL_IF(ctx->sync_sentinel == nullptr || !ctx->sync_sentinel->Fill(0U),
                     SetError("Failed to allocate Pi0.5 sync sentinel"));

  // Vision workspaces.
  ctx->vision_ws.source = alloc(static_cast<size_t>(kMaxSupportedCameras) * v.image_size_pixels *
                                v.image_size_pixels * 3U);
  ctx->vision_ws.patches = alloc(static_cast<size_t>(max_v_tokens) * patch_dim * elem);
  ctx->vision_ws.patch_embedding = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.hidden = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.residual = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.normalized = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.query = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.key = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.value = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.attention = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.projected = alloc(static_cast<size_t>(max_v_tokens) * v.hidden_size * elem);
  ctx->vision_ws.feed_forward =
      alloc(static_cast<size_t>(max_v_tokens) * v.feed_forward_size * elem);

  // VLM prefix workspaces.
  const int32_t lm_q = lm.head_count * lm.head_size;
  const int32_t lm_kv = lm.key_value_head_count * lm.head_size;
  ctx->vlm_ws.text_tokens = alloc(static_cast<size_t>(cfg.tokenizer_max_length) * sizeof(int32_t));
  ctx->vlm_ws.positions = alloc(static_cast<size_t>(max_prefix) * sizeof(int32_t));
  ctx->vlm_ws.hidden = alloc(static_cast<size_t>(max_prefix) * lm.hidden_size * elem);
  // Vision writes directly into vlm_ws.hidden[0..vision_tokens) to eliminate D2D scatter copy.
  ctx->vision_ws.embedding = memory::Buffer::CreateDeviceBufferView(
      ctx->vlm_ws.hidden, 0U, static_cast<size_t>(max_v_tokens) * lm.hidden_size * elem);
  // Pre-fill prefix RoPE positions [0..max_prefix-1] once on device (eliminates per-call H2D).
  std::vector<int32_t> init_prefix_pos(static_cast<size_t>(max_prefix));
  for (int32_t i = 0; i < max_prefix; ++i) {
    init_prefix_pos[static_cast<size_t>(i)] = i;
  }
  OMNI_RETURN_VAL_IF(
      ctx->vlm_ws.positions == nullptr ||
          !ctx->vlm_ws.positions->CopyFromHost(init_prefix_pos.data(),
                                               init_prefix_pos.size() * sizeof(int32_t)),
      SetError("Failed to initialize Pi0.5 prefix positions"));
  ctx->vlm_ws.normalized = alloc(static_cast<size_t>(max_prefix) * lm.hidden_size * elem);
  ctx->vlm_ws.query = alloc(static_cast<size_t>(max_prefix) * lm_q * elem);
  ctx->vlm_ws.key = alloc(static_cast<size_t>(max_prefix) * lm_kv * elem);
  ctx->vlm_ws.query_rotated = alloc(static_cast<size_t>(max_prefix) * lm_q * elem);
  ctx->vlm_ws.key_rotated = alloc(static_cast<size_t>(max_prefix) * lm_kv * elem);
  ctx->vlm_ws.value = alloc(static_cast<size_t>(max_prefix) * lm_kv * elem);
  ctx->vlm_ws.attention = alloc(static_cast<size_t>(max_prefix) * lm_q * elem);
  ctx->vlm_ws.projected = alloc(static_cast<size_t>(max_prefix) * lm.hidden_size * elem);
  ctx->vlm_ws.ffn_gate = alloc(static_cast<size_t>(max_prefix) * lm.feed_forward_size * elem);
  ctx->vlm_ws.ffn_up = alloc(static_cast<size_t>(max_prefix) * lm.feed_forward_size * elem);

  // Action Expert workspaces (fixed action_horizon rows).
  const int32_t horizon = cfg.action_horizon;
  const int32_t ex_q = ex.head_count * ex.head_size;
  const int32_t ex_kv = ex.key_value_head_count * ex.head_size;
  ctx->expert_ws.action = alloc(static_cast<size_t>(horizon) * cfg.action_dim * elem);
  ctx->expert_ws.hidden = alloc(static_cast<size_t>(horizon) * ex.hidden_size * elem);
  ctx->expert_ws.normalized = alloc(static_cast<size_t>(horizon) * ex.hidden_size * elem);
  ctx->expert_ws.query = alloc(static_cast<size_t>(horizon) * ex_q * elem);
  ctx->expert_ws.key = alloc(static_cast<size_t>(horizon) * ex_kv * elem);
  ctx->expert_ws.query_rotated = alloc(static_cast<size_t>(horizon) * ex_q * elem);
  ctx->expert_ws.key_rotated = alloc(static_cast<size_t>(horizon) * ex_kv * elem);
  ctx->expert_ws.value = alloc(static_cast<size_t>(horizon) * ex_kv * elem);
  ctx->expert_ws.positions = alloc(static_cast<size_t>(horizon) * sizeof(int32_t));
  ctx->expert_ws.cache_position = alloc(sizeof(int32_t));
  ctx->expert_ws.attention = alloc(static_cast<size_t>(horizon) * ex_q * elem);
  ctx->expert_ws.projected = alloc(static_cast<size_t>(horizon) * ex.hidden_size * elem);
  ctx->expert_ws.ffn_gate = alloc(static_cast<size_t>(horizon) * ex.feed_forward_size * elem);
  ctx->expert_ws.ffn_up = alloc(static_cast<size_t>(horizon) * ex.feed_forward_size * elem);
  ctx->expert_ws.velocity = alloc(static_cast<size_t>(horizon) * cfg.action_dim * elem);

  // Shared 18-layer KV cache.
  ctx->kv_state.cache_capacity = cache_cap;
  ctx->kv_state.key_caches.resize(static_cast<size_t>(lm.layer_count));
  ctx->kv_state.value_caches.resize(static_cast<size_t>(lm.layer_count));
  const size_t kv_layer_bytes = static_cast<size_t>(cache_cap) * lm_kv * elem;
  for (int32_t l = 0; l < lm.layer_count; ++l) {
    ctx->kv_state.key_caches[static_cast<size_t>(l)] = alloc(kv_layer_bytes);
    ctx->kv_state.value_caches[static_cast<size_t>(l)] = alloc(kv_layer_bytes);
    OMNI_RETURN_VAL_IF(ctx->kv_state.key_caches[static_cast<size_t>(l)] == nullptr ||
                           ctx->kv_state.value_caches[static_cast<size_t>(l)] == nullptr,
                       SetError("Failed to allocate Pi0.5 shared KV cache"));
  }

  OMNI_RETURN_VAL_IF(ctx->vision_ws.embedding == nullptr || ctx->vlm_ws.ffn_up == nullptr ||
                         ctx->expert_ws.velocity == nullptr,
                     SetError("Failed to allocate Pi0.5 device workspaces"));
  context_ = std::move(ctx);
  return true;
}

backend::ExecutionPlan *Pi05Executor::GetOrBuildVisionPlan(const int32_t batch_count) {
  OMNI_RETURN_VAL_IF(context_ == nullptr, nullptr);
  const auto it = context_->vision_plans.find(batch_count);
  if (it != context_->vision_plans.end()) {
    return it->second.get();
  }
  OperatorGraphBindings bindings;
  if (!BuildVisionBindings(batch_count, &bindings)) {
    SetError("Failed to build Pi0.5 vision bindings");
    return nullptr;
  }
  std::vector<backend::ComputeNode> nodes;
  OperatorGraphConfig graph_config = model_.graph_config();
  if (!graph_config.Append("vision", bindings, {}, &nodes)) {
    SetError("Failed to expand Pi0.5 vision graph: " + graph_config.error_message());
    return nullptr;
  }
  std::unique_ptr<backend::ExecutionPlan> built;
  if (!model_.backend()->CreateExecutionPlan(model_.compute_scalar_type(), nodes,
                                             context_->sync_sentinel->allocation(), &built)) {
    SetError("Failed to create Pi0.5 vision execution plan");
    return nullptr;
  }
  backend::ExecutionPlan *const plan = built.get();
  context_->vision_plans.emplace(batch_count, std::move(built));
  return plan;
}

backend::ExecutionPlan *Pi05Executor::GetOrBuildPrefixPlan(const int32_t vision_token_count,
                                                           const int32_t text_token_count) {
  OMNI_RETURN_VAL_IF(context_ == nullptr, nullptr);
  const int32_t key = (vision_token_count << 12) | (text_token_count & 0xFFF);
  const auto it = context_->prefix_plans.find(key);
  if (it != context_->prefix_plans.end()) {
    return it->second.get();
  }
  if (context_->prefix_plans.size() >= kMaxCachedPrefixPlans) {
    context_->prefix_plans.clear();
  }

  std::vector<backend::ComputeNode> nodes;
  OperatorGraphConfig graph_config = model_.graph_config();
  OperatorGraphBindings emb_bindings;
  if (!BuildEmbeddingBindings(text_token_count, vision_token_count, &emb_bindings)) {
    SetError("Failed to build Pi0.5 embedding bindings");
    return nullptr;
  }
  if (!graph_config.Append("embedding", emb_bindings, {}, &nodes)) {
    SetError("Failed to expand Pi0.5 embedding graph: " + graph_config.error_message());
    return nullptr;
  }

  OperatorGraphBindings prefix_bindings;
  OperatorIterationBinder prefix_binder;
  if (!BuildVlmPrefixBindings(vision_token_count + text_token_count, &prefix_bindings,
                              &prefix_binder)) {
    SetError("Failed to build Pi0.5 VLM prefix bindings");
    return nullptr;
  }
  if (!graph_config.Append("vlm_prefix", prefix_bindings, prefix_binder, &nodes)) {
    SetError("Failed to expand Pi0.5 VLM prefix graph: " + graph_config.error_message());
    return nullptr;
  }

  std::unique_ptr<backend::ExecutionPlan> built;
  if (!model_.backend()->CreateExecutionPlan(model_.compute_scalar_type(), nodes,
                                             context_->sync_sentinel->allocation(), &built)) {
    SetError("Failed to create Pi0.5 VLM prefix execution plan");
    return nullptr;
  }
  backend::ExecutionPlan *const plan = built.get();
  context_->prefix_plans.emplace(key, std::move(built));
  return plan;
}

backend::ExecutionPlan *Pi05Executor::GetOrBuildExpertPlan(const int32_t num_steps) {
  OMNI_RETURN_VAL_IF(context_ == nullptr, nullptr);
  const auto it = context_->expert_plans.find(num_steps);
  if (it != context_->expert_plans.end()) {
    return it->second.get();
  }

  const memory::Buffer *adarms_buffer = nullptr;
  if (num_steps == model_.default_adarms_table().num_steps &&
      model_.default_adarms_table().buffer != nullptr) {
    adarms_buffer = model_.default_adarms_table().buffer.get();
  } else {
    auto tbl_it = context_->custom_adarms_tables.find(num_steps);
    if (tbl_it == context_->custom_adarms_tables.end()) {
      Pi05Model::AdaRmsDeviceTable custom_table;
      std::string table_error;
      if (!model_.BuildAdaRmsDeviceTable(num_steps, &custom_table, &table_error)) {
        SetError("Failed to build Pi0.5 adaRMS table: " + table_error);
        return nullptr;
      }
      tbl_it = context_->custom_adarms_tables.emplace(num_steps, std::move(custom_table)).first;
    }
    adarms_buffer = tbl_it->second.buffer.get();
  }
  if (adarms_buffer == nullptr) {
    SetError("Pi0.5 adaRMS table buffer is null");
    return nullptr;
  }

  // Unroll all Euler flow-matching steps into one resident CUDA Graph for minimal launch overhead.
  std::vector<backend::ComputeNode> nodes;
  OperatorGraphConfig graph_config = model_.graph_config();
  for (int32_t step = 0; step < num_steps; ++step) {
    OperatorGraphBindings step_bindings;
    OperatorIterationBinder step_binder;
    if (!BuildExpertStepBindings(step, num_steps, *adarms_buffer, &step_bindings, &step_binder)) {
      SetError("Failed to build Pi0.5 expert step bindings");
      return nullptr;
    }
    if (!graph_config.Append("expert_step", step_bindings, step_binder, &nodes)) {
      SetError("Failed to expand Pi0.5 expert step graph: " + graph_config.error_message());
      return nullptr;
    }
  }

  std::unique_ptr<backend::ExecutionPlan> built;
  if (!model_.backend()->CreateExecutionPlan(model_.compute_scalar_type(), nodes,
                                             context_->expert_ws.action->allocation(), &built)) {
    SetError("Failed to create Pi0.5 unrolled expert execution plan");
    return nullptr;
  }
  backend::ExecutionPlan *const plan = built.get();
  context_->expert_plans.emplace(num_steps, std::move(built));
  return plan;
}

bool Pi05Executor::UploadInitialNoise(const Pi05ActionRequest &request) {
  const Pi05ModelConfig &cfg = model_.model_config();
  const size_t total = static_cast<size_t>(cfg.action_horizon) * static_cast<size_t>(cfg.action_dim);
  std::vector<float> noise;
  if (!request.initial_noise.empty()) {
    OMNI_RETURN_VAL_IF(request.initial_noise.size() != total,
                       SetError("Pi0.5 initial_noise size mismatch"));
    noise = request.initial_noise;
  } else {
    noise.resize(total);
    std::mt19937_64 rng(request.seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (size_t i = 0U; i < total; ++i) {
      noise[i] = dist(rng);
    }
  }

  const backend::ScalarType dtype = model_.compute_scalar_type();
  if (dtype == backend::ScalarType::kFloat32) {
    return context_->expert_ws.action->CopyFromHost(noise.data(), total * sizeof(float));
  }
  std::vector<uint16_t> packed(total);
  for (size_t i = 0U; i < total; ++i) {
    packed[i] = dtype == backend::ScalarType::kBFloat16 ? FloatToBFloat16(noise[i])
                                                        : FloatToFloat16(noise[i]);
  }
  return context_->expert_ws.action->CopyFromHost(packed.data(), total * sizeof(uint16_t));
}

bool Pi05Executor::PredictAction(const Pi05ActionRequest &request,
                                 Pi05ActionResult *const result) {
  ClearError();
  OMNI_RETURN_VAL_IF(result == nullptr, SetError("Pi0.5 action result is null"));
  OMNI_RETURN_VAL_IF(!is_initialized_ || context_ == nullptr || processor_ == nullptr,
                     SetError("Pi05Executor is not initialized"));

  const auto total_start = std::chrono::steady_clock::now();
  const Pi05ModelConfig &cfg = model_.model_config();
  const int32_t num_steps =
      request.num_inference_steps > 0 ? request.num_inference_steps : cfg.num_inference_steps;
  OMNI_RETURN_VAL_IF(num_steps <= 0 || num_steps > 100,
                     SetError("Invalid Pi0.5 num_inference_steps"));

  Pi05Processor::PreparedInputs prepared;
  std::string prep_error;
  OMNI_RETURN_VAL_IF(!processor_->Prepare(request, &prepared, &prep_error), SetError(prep_error));
  OMNI_RETURN_VAL_IF(prepared.active_camera_count > kMaxSupportedCameras,
                     SetError("Too many active Pi0.5 cameras (max 4)"));

  const int32_t vision_tokens = prepared.active_camera_count * cfg.vision.num_positions;
  const int32_t text_tokens = static_cast<int32_t>(prepared.text_tokens.size());
  const int32_t prefix_tokens = vision_tokens + text_tokens;
  OMNI_RETURN_VAL_IF(prefix_tokens + cfg.action_horizon > context_->kv_state.cache_capacity,
                     SetError("Pi0.5 prefix + action_horizon exceeds KV cache capacity"));

  // Stage 1: Batched multi-camera SigLIP vision encoding + multimodal projector.
  OMNI_RETURN_VAL_IF(
      !context_->vision_ws.source->CopyFromHost(prepared.batched_rgb_pixels.data(),
                                                prepared.batched_rgb_pixels.size()),
      SetError("Failed to upload Pi0.5 camera frames"));
  backend::ExecutionPlan *const vision_plan = GetOrBuildVisionPlan(prepared.active_camera_count);
  OMNI_RETURN_VAL_IF(vision_plan == nullptr, false);
  int32_t sentinel_value = 0;
  double vision_ms = 0.0;
  OMNI_RETURN_VAL_IF(!vision_plan->Run(sizeof(int32_t), &sentinel_value, &vision_ms),
                     SetError("Failed to execute Pi0.5 vision plan"));

  // Stage 2: Vision embeddings are already in vlm_ws.hidden[0..vision_tokens); run VLM prefix.
  const size_t elem = RuntimeElementSize();
  OMNI_RETURN_VAL_IF(!context_->vlm_ws.text_tokens->CopyFromHost(
                         prepared.text_tokens.data(), prepared.text_tokens.size() * sizeof(int32_t)),
                     SetError("Failed to upload Pi0.5 text tokens"));

  backend::ExecutionPlan *const prefix_plan = GetOrBuildPrefixPlan(vision_tokens, text_tokens);
  OMNI_RETURN_VAL_IF(prefix_plan == nullptr, false);
  double prefill_ms = 0.0;
  OMNI_RETURN_VAL_IF(!prefix_plan->Run(sizeof(int32_t), &sentinel_value, &prefill_ms),
                     SetError("Failed to execute Pi0.5 VLM prefix plan"));

  // Stage 3: Unrolled N-step Flow-Matching Action Expert (single resident CUDA Graph).
  OMNI_RETURN_VAL_IF(!UploadInitialNoise(request), SetError("Failed to upload Pi0.5 noise"));
  std::vector<int32_t> expert_pos(static_cast<size_t>(cfg.action_horizon));
  for (int32_t i = 0; i < cfg.action_horizon; ++i) {
    expert_pos[static_cast<size_t>(i)] = prefix_tokens + i;
  }
  OMNI_RETURN_VAL_IF(!context_->expert_ws.positions->CopyFromHost(
                         expert_pos.data(), expert_pos.size() * sizeof(int32_t)),
                     SetError("Failed to upload Pi0.5 expert positions"));
  OMNI_RETURN_VAL_IF(!context_->expert_ws.cache_position->CopyFromHost(
                         &prefix_tokens, sizeof(int32_t)),
                     SetError("Failed to upload Pi0.5 expert cache_position"));

  backend::ExecutionPlan *const expert_plan = GetOrBuildExpertPlan(num_steps);
  OMNI_RETURN_VAL_IF(expert_plan == nullptr, false);
  const size_t total_action_elems =
      static_cast<size_t>(cfg.action_horizon) * static_cast<size_t>(cfg.action_dim);
  std::vector<uint8_t> raw_action_bytes(total_action_elems * elem);
  double expert_ms = 0.0;
  OMNI_RETURN_VAL_IF(
      !expert_plan->Run(raw_action_bytes.size(), raw_action_bytes.data(), &expert_ms),
      SetError("Failed to execute Pi0.5 expert plan"));

  std::vector<float> raw_full_actions(total_action_elems);
  const backend::ScalarType dtype = model_.compute_scalar_type();
  if (dtype == backend::ScalarType::kFloat32) {
    std::memcpy(raw_full_actions.data(), raw_action_bytes.data(), raw_action_bytes.size());
  } else {
    const auto *const packed = reinterpret_cast<const uint16_t *>(raw_action_bytes.data());
    for (size_t i = 0U; i < total_action_elems; ++i) {
      raw_full_actions[i] = dtype == backend::ScalarType::kBFloat16 ? BFloat16ToFloat(packed[i])
                                                                    : Float16ToFloat(packed[i]);
    }
  }

  std::string unnorm_error;
  OMNI_RETURN_VAL_IF(!processor_->UnnormalizeActions(raw_full_actions,
                                                     request.enable_action_unnormalization,
                                                     &result->full_actions, &result->actions,
                                                     &unnorm_error),
                     SetError(unnorm_error));

  result->action_horizon = cfg.action_horizon;
  result->action_dim = cfg.action_dim;
  result->action_effective_dim = std::min(cfg.action_effective_dim, cfg.action_dim);
  result->active_camera_count = prepared.active_camera_count;
  result->prefix_token_count = prefix_tokens;
  result->vision_time_ms = vision_ms;
  result->prefill_time_ms = prefill_ms;
  result->expert_time_ms = expert_ms;
  result->total_time_ms = ElapsedMs(total_start);
  result->formatted_prompt = std::move(prepared.formatted_prompt);
  return true;
}

bool Pi05Executor::Execute(const ModelRequest &request, ModelResult *const result) {
  ClearError();
  OMNI_RETURN_VAL_IF(result == nullptr, SetError("ModelResult output is null"));
  const auto *const action_req = std::get_if<ActionRequest>(&request);
  OMNI_RETURN_VAL_IF(action_req == nullptr,
                     SetError("Pi05Executor only supports ActionRequest via Execute()"));

  Pi05ActionRequest pi_req;
  pi_req.prompt = "execute task";
  pi_req.state = action_req->state;
  for (size_t i = 0U; i < action_req->observations.size(); ++i) {
    const memory::TensorPtr &obs = action_req->observations[i];
    OMNI_RETURN_VAL_IF(obs == nullptr || obs->shape().size() != 3U,
                       SetError("ActionRequest observation must be HWC uint8 tensor"));
    Pi05CameraInput cam;
    cam.name = "cam_" + std::to_string(i);
    cam.height_pixels = static_cast<int32_t>(obs->shape()[0U]);
    cam.width_pixels = static_cast<int32_t>(obs->shape()[1U]);
    cam.is_active = true;
    cam.rgb_pixels.resize(obs->buffer()->size_bytes());
    OMNI_RETURN_VAL_IF(!obs->buffer()->CopyToHost(cam.rgb_pixels.size(), cam.rgb_pixels.data()),
                       SetError("Failed to read ActionRequest observation bytes"));
    pi_req.cameras.push_back(std::move(cam));
  }

  Pi05ActionResult pi_res;
  OMNI_RETURN_VAL_IF(!PredictAction(pi_req, &pi_res), false);
  ActionResult out;
  out.actions = std::move(pi_res.actions);
  out.horizon = pi_res.action_horizon;
  out.action_size = pi_res.action_effective_dim;
  *result = std::move(out);
  return true;
}

} // namespace pi05
} // namespace inference
} // namespace omni_runtime

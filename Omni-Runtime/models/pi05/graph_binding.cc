#include "Omni-Runtime/models/pi05/executor.h"

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace pi05 {

backend::DeviceView Pi05Executor::WeightView(const std::string &name) const {
  const auto it = model_.weights().find(name);
  return it == model_.weights().end() ? backend::DeviceView{} : it->second->buffer()->view();
}

bool Pi05Executor::BuildVisionBindings(const int32_t batch_count,
                                       OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF_LOG(bindings == nullptr || context_ == nullptr || batch_count <= 0 ||
                             batch_count > kMaxSupportedCameras,
                         false, ERROR, "Invalid Pi0.5 vision graph bindings");
  const Pi05VisionConfig &v = model_.model_config().vision;
  const int32_t grid_size = v.image_size_pixels / v.patch_size_pixels;
  const int32_t frame_tokens = grid_size * grid_size;
  const int32_t total_tokens = frame_tokens * batch_count;
  const int32_t patch_dim = v.patch_size_pixels * v.patch_size_pixels * 3;
  const size_t elem = RuntimeElementSize();
  const VisionWorkspaces &ws = context_->vision_ws;

  *bindings =
      MakeOperatorGraphBindings([this](const std::string &name) { return WeightView(name); });
  bindings->values = {
      {"image_size", v.image_size_pixels},
      {"patch_size", v.patch_size_pixels},
      {"merge_size", 1},
      {"grid_size", grid_size},
      {"vision_layers", v.layer_count},
      {"v_batch", batch_count},
      {"v_frame_tokens", frame_tokens},
      {"v_tokens", total_tokens},
      {"v_patch_dim", patch_dim},
      {"v_hidden", v.hidden_size},
      {"v_heads", v.head_count},
      {"v_head_size", v.head_size},
      {"v_ffn", v.feed_forward_size},
      {"v_epsilon", v.layer_norm_epsilon},
      {"v_hidden_values", static_cast<uint64_t>(total_tokens) * static_cast<uint64_t>(v.hidden_size)},
      {"v_ffn_values",
       static_cast<uint64_t>(total_tokens) * static_cast<uint64_t>(v.feed_forward_size)},
      {"vlm_hidden", model_.model_config().vlm.hidden_size},
      {"vision_source",
       ws.source->view().Slice(0U, static_cast<size_t>(batch_count) *
                                       static_cast<size_t>(v.image_size_pixels) *
                                       static_cast<size_t>(v.image_size_pixels) * 3U)},
      {"vision_patches",
       ws.patches->view().Slice(0U, static_cast<size_t>(total_tokens) * patch_dim * elem)},
      {"vision_patch_embedding",
       ws.patch_embedding->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_hidden",
       ws.hidden->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_residual",
       ws.residual->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_normalized",
       ws.normalized->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_query",
       ws.query->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_key",
       ws.key->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_value",
       ws.value->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_attention",
       ws.attention->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_projected",
       ws.projected->view().Slice(0U, static_cast<size_t>(total_tokens) * v.hidden_size * elem)},
      {"vision_feed_forward",
       ws.feed_forward->view().Slice(
           0U, static_cast<size_t>(total_tokens) * v.feed_forward_size * elem)},
      {"image_embedding",
       ws.embedding->view().Slice(
           0U, static_cast<size_t>(total_tokens) * model_.model_config().vlm.hidden_size * elem)},
  };
  return true;
}

bool Pi05Executor::BuildEmbeddingBindings(const int32_t text_token_count,
                                          const int32_t vision_token_count,
                                          OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF_LOG(bindings == nullptr || context_ == nullptr || text_token_count <= 0 ||
                             vision_token_count < 0,
                         false, ERROR, "Invalid Pi0.5 embedding graph bindings");
  const Pi05TransformerConfig &lm = model_.model_config().vlm;
  const size_t elem = RuntimeElementSize();
  const size_t text_offset_bytes = static_cast<size_t>(vision_token_count) * lm.hidden_size * elem;
  const size_t text_bytes = static_cast<size_t>(text_token_count) * lm.hidden_size * elem;

  *bindings =
      MakeOperatorGraphBindings([this](const std::string &name) { return WeightView(name); });
  bindings->values = {
      {"text_token_count", text_token_count},
      {"vlm_hidden", lm.hidden_size},
      {"text_tokens", context_->vlm_ws.text_tokens->view().Slice(
                          0U, static_cast<size_t>(text_token_count) * sizeof(int32_t))},
      // Write text embeddings directly after vision embeddings in vlm_ws.hidden (zero-copy concat).
      {"text_embedding", context_->vlm_ws.hidden->view().Slice(text_offset_bytes, text_bytes)},
  };
  return true;
}

bool Pi05Executor::BuildVlmPrefixBindings(const int32_t prefix_token_count,
                                          OperatorGraphBindings *const bindings,
                                          OperatorIterationBinder *const binder) const {
  OMNI_RETURN_VAL_IF_LOG(
      bindings == nullptr || binder == nullptr || context_ == nullptr || prefix_token_count <= 0,
      false, ERROR, "Invalid Pi0.5 VLM prefix graph bindings");
  const Pi05TransformerConfig &lm = model_.model_config().vlm;
  const int32_t q_size = lm.head_count * lm.head_size;
  const int32_t kv_size = lm.key_value_head_count * lm.head_size;
  const size_t elem = RuntimeElementSize();
  const VlmWorkspaces &ws = context_->vlm_ws;

  *bindings =
      MakeOperatorGraphBindings([this](const std::string &name) { return WeightView(name); });
  bindings->values = {
      {"vlm_layers", lm.layer_count},
      {"prefix_tokens", prefix_token_count},
      {"vlm_hidden", lm.hidden_size},
      {"vlm_q_size", q_size},
      {"vlm_kv_size", kv_size},
      {"vlm_heads", lm.head_count},
      {"vlm_kv_heads", lm.key_value_head_count},
      {"vlm_head_size", lm.head_size},
      {"vlm_rope_half", lm.head_size / 2},
      {"vlm_rope_base", lm.rope_frequency_base},
      {"vlm_ffn", lm.feed_forward_size},
      {"vlm_epsilon", lm.rms_norm_epsilon},
      {"cache_capacity", context_->kv_state.cache_capacity},
      {"vlm_hidden_values",
       static_cast<uint64_t>(prefix_token_count) * static_cast<uint64_t>(lm.hidden_size)},
      {"vlm_ffn_values",
       static_cast<uint64_t>(prefix_token_count) * static_cast<uint64_t>(lm.feed_forward_size)},
      {"vlm_positions", ws.positions->view().Slice(
                            0U, static_cast<size_t>(prefix_token_count) * sizeof(int32_t))},
      {"vlm_hidden_buf",
       ws.hidden->view().Slice(0U, static_cast<size_t>(prefix_token_count) * lm.hidden_size * elem)},
      {"vlm_normalized", ws.normalized->view().Slice(
                             0U, static_cast<size_t>(prefix_token_count) * lm.hidden_size * elem)},
      {"vlm_query",
       ws.query->view().Slice(0U, static_cast<size_t>(prefix_token_count) * q_size * elem)},
      {"vlm_key",
       ws.key->view().Slice(0U, static_cast<size_t>(prefix_token_count) * kv_size * elem)},
      {"vlm_query_rotated", ws.query_rotated->view().Slice(
                                0U, static_cast<size_t>(prefix_token_count) * q_size * elem)},
      {"vlm_key_rotated", ws.key_rotated->view().Slice(
                              0U, static_cast<size_t>(prefix_token_count) * kv_size * elem)},
      {"vlm_value",
       ws.value->view().Slice(0U, static_cast<size_t>(prefix_token_count) * kv_size * elem)},
      {"vlm_attention",
       ws.attention->view().Slice(0U, static_cast<size_t>(prefix_token_count) * q_size * elem)},
      {"vlm_projected", ws.projected->view().Slice(
                            0U, static_cast<size_t>(prefix_token_count) * lm.hidden_size * elem)},
      {"vlm_ffn_gate", ws.ffn_gate->view().Slice(
                           0U, static_cast<size_t>(prefix_token_count) * lm.feed_forward_size * elem)},
      {"vlm_ffn_up", ws.ffn_up->view().Slice(
                         0U, static_cast<size_t>(prefix_token_count) * lm.feed_forward_size * elem)},
  };

  *binder = [this](const std::string &loop_var, const int32_t layer,
                   OperatorGraphBindings *const iter) {
    if (loop_var != "layer") {
      return true;
    }
    OMNI_RETURN_VAL_IF(iter == nullptr || layer < 0 ||
                           static_cast<size_t>(layer) >= context_->kv_state.key_caches.size(),
                       false);
    iter->values["layer_key_cache"] = context_->kv_state.key_caches[static_cast<size_t>(layer)]->view();
    iter->values["layer_value_cache"] =
        context_->kv_state.value_caches[static_cast<size_t>(layer)]->view();
    return true;
  };
  return true;
}

bool Pi05Executor::BuildExpertStepBindings(const int32_t step_index, const int32_t num_steps,
                                           const memory::Buffer &adarms_buffer,
                                           OperatorGraphBindings *const bindings,
                                           OperatorIterationBinder *const binder) const {
  OMNI_RETURN_VAL_IF_LOG(bindings == nullptr || binder == nullptr || context_ == nullptr ||
                             step_index < 0 || step_index >= num_steps,
                         false, ERROR, "Invalid Pi0.5 expert step graph bindings");
  const Pi05ModelConfig &cfg = model_.model_config();
  const Pi05TransformerConfig &ex = cfg.expert;
  const int32_t horizon = cfg.action_horizon;
  const int32_t action_dim = cfg.action_dim;
  const int32_t q_size = ex.head_count * ex.head_size;
  const int32_t kv_size = ex.key_value_head_count * ex.head_size;
  const size_t elem = RuntimeElementSize();
  const ExpertWorkspaces &ws = context_->expert_ws;

  const size_t vec_bytes = static_cast<size_t>(ex.hidden_size) * elem;
  const size_t block_bytes = 3U * vec_bytes;
  const int32_t blocks_per_step = 2 * ex.layer_count + 1;
  const size_t step_offset =
      static_cast<size_t>(step_index) * static_cast<size_t>(blocks_per_step) * block_bytes;
  const size_t output_block_offset =
      step_offset + static_cast<size_t>(2 * ex.layer_count) * block_bytes;

  *bindings =
      MakeOperatorGraphBindings([this](const std::string &name) { return WeightView(name); });
  bindings->values = {
      {"expert_layers", ex.layer_count},
      {"action_horizon", horizon},
      {"action_dim", action_dim},
      {"expert_hidden", ex.hidden_size},
      {"expert_q_size", q_size},
      {"expert_kv_size", kv_size},
      {"expert_heads", ex.head_count},
      {"expert_kv_heads", ex.key_value_head_count},
      {"expert_head_size", ex.head_size},
      {"expert_rope_half", ex.head_size / 2},
      {"expert_rope_base", ex.rope_frequency_base},
      {"expert_ffn", ex.feed_forward_size},
      {"expert_epsilon", ex.rms_norm_epsilon},
      {"cache_capacity", context_->kv_state.cache_capacity},
      {"flow_dt", -1.0F / static_cast<float>(num_steps)},
      {"expert_hidden_values",
       static_cast<uint64_t>(horizon) * static_cast<uint64_t>(ex.hidden_size)},
      {"expert_ffn_values",
       static_cast<uint64_t>(horizon) * static_cast<uint64_t>(ex.feed_forward_size)},
      {"expert_action_values",
       static_cast<uint64_t>(horizon) * static_cast<uint64_t>(action_dim)},
      {"expert_action", ws.action->view()},
      {"expert_hidden_buf", ws.hidden->view()},
      {"expert_normalized", ws.normalized->view()},
      {"expert_query", ws.query->view()},
      {"expert_key", ws.key->view()},
      {"expert_query_rotated", ws.query_rotated->view()},
      {"expert_key_rotated", ws.key_rotated->view()},
      {"expert_value", ws.value->view()},
      {"expert_positions", ws.positions->view()},
      {"expert_cache_position", ws.cache_position->view()},
      {"expert_attention", ws.attention->view()},
      {"expert_projected", ws.projected->view()},
      {"expert_ffn_gate", ws.ffn_gate->view()},
      {"expert_ffn_up", ws.ffn_up->view()},
      {"expert_velocity", ws.velocity->view()},
      {"output_scale", adarms_buffer.view().Slice(output_block_offset, vec_bytes)},
      {"output_shift", adarms_buffer.view().Slice(output_block_offset + vec_bytes, vec_bytes)},
  };

  *binder = [this, &adarms_buffer, step_offset, vec_bytes, block_bytes](
                const std::string &loop_var, const int32_t layer,
                OperatorGraphBindings *const iter) {
    if (loop_var != "layer") {
      return true;
    }
    OMNI_RETURN_VAL_IF(iter == nullptr || layer < 0 ||
                           static_cast<size_t>(layer) >= context_->kv_state.key_caches.size(),
                       false);
    const size_t attn_off = step_offset + static_cast<size_t>(2 * layer) * block_bytes;
    const size_t ffn_off = step_offset + static_cast<size_t>(2 * layer + 1) * block_bytes;
    iter->values["layer_key_cache"] =
        context_->kv_state.key_caches[static_cast<size_t>(layer)]->view();
    iter->values["layer_value_cache"] =
        context_->kv_state.value_caches[static_cast<size_t>(layer)]->view();
    iter->values["layer_attn_scale"] = adarms_buffer.view().Slice(attn_off, vec_bytes);
    iter->values["layer_attn_shift"] = adarms_buffer.view().Slice(attn_off + vec_bytes, vec_bytes);
    iter->values["layer_attn_gate"] =
        adarms_buffer.view().Slice(attn_off + 2U * vec_bytes, vec_bytes);
    iter->values["layer_ffn_scale"] = adarms_buffer.view().Slice(ffn_off, vec_bytes);
    iter->values["layer_ffn_shift"] = adarms_buffer.view().Slice(ffn_off + vec_bytes, vec_bytes);
    iter->values["layer_ffn_gate"] =
        adarms_buffer.view().Slice(ffn_off + 2U * vec_bytes, vec_bytes);
    return true;
  };
  return true;
}

} // namespace pi05
} // namespace inference
} // namespace omni_runtime

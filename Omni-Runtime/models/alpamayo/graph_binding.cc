#include "Omni-Runtime/models/alpamayo/executor.h"
#include "Omni-Runtime/models/alpamayo/model.h"

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {

backend::DeviceView AlpamayoExecutor::View(const std::string &name) const {
  const auto iterator = model_.data().weights.find(name);
  return iterator == model_.data().weights.end() ? backend::DeviceView{}
                                                 : iterator->second->buffer()->view();
}

bool AlpamayoExecutor::BuildVisionBindings(const int32_t resized_width,
                                           const int32_t resized_height, const int32_t batch_count,
                                           OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF_LOG(bindings == nullptr || context_ == nullptr || resized_width <= 0 ||
                             resized_height <= 0 || batch_count <= 0,
                         false, ERROR, "Invalid Alpamayo vision graph bindings");
  const auto &v = model_.data().model_config.vision;
  const int32_t grid_height = resized_height / v.patch_size;
  const int32_t grid_width = resized_width / v.patch_size;
  const int32_t v_frame_tokens = grid_height * grid_width;
  const int32_t v_tokens = v_frame_tokens * batch_count;
  const int32_t merge_area = v.spatial_merge_size * v.spatial_merge_size;
  const int32_t merged_tokens = v_tokens / merge_area;
  const int32_t merged_hidden = v.hidden_size * merge_area;
  const int32_t patch_dim = v.patch_size * v.patch_size * 3;
  const auto &ws = context_->vision_workspaces;
  const size_t elem = RuntimeElementSize();

  *bindings = MakeOperatorGraphBindings([this](const std::string &name) { return View(name); });
  bindings->values = {
      {"resized_width", resized_width},
      {"resized_height", resized_height},
      {"patch_size", v.patch_size},
      {"merge_size", v.spatial_merge_size},
      {"grid_height", grid_height},
      {"grid_width", grid_width},
      {"position_grid_size", v.position_grid_size},
      {"vision_layers", v.layer_count},
      {"v_batch", batch_count},
      {"v_frame_tokens", v_frame_tokens},
      {"v_tokens", v_tokens},
      {"v_patch_dim", patch_dim},
      {"v_hidden", v.hidden_size},
      {"v_heads", v.head_count},
      {"v_head_size", v.head_size},
      {"v_ffn", v.feed_forward_size},
      {"v_epsilon", v.layer_norm_epsilon},
      {"v_hidden_values", static_cast<uint64_t>(v_tokens) * v.hidden_size},
      {"v_ffn_values", static_cast<uint64_t>(v_tokens) * v.feed_forward_size},
      {"merged_tokens", merged_tokens},
      {"merged_hidden", merged_hidden},
      {"projector_hidden", v.projector_hidden_size},
      {"projector_values", static_cast<uint64_t>(merged_tokens) * v.projector_hidden_size},
      {"projection_size", v.projection_size},
      {"vision_source",
       ws.source->view().Slice(0U, static_cast<size_t>(batch_count) * resized_width *
                                       resized_height * 3U)},
      {"vision_patches",
       ws.patches->view().Slice(0U, static_cast<size_t>(v_tokens) * patch_dim * elem)},
      {"vision_patch_embedding",
       ws.patch_embedding->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_hidden",
       ws.hidden->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_residual",
       ws.residual->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_normalized",
       ws.normalized->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_query",
       ws.query->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_key",
       ws.key->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_value",
       ws.value->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_attention",
       ws.attention->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_projected",
       ws.projected->view().Slice(0U, static_cast<size_t>(v_tokens) * v.hidden_size * elem)},
      {"vision_feed_forward", ws.feed_forward->view().Slice(
                                  0U, static_cast<size_t>(v_tokens) * v.feed_forward_size * elem)},
      {"vision_projector_hidden",
       ws.projector_hidden->view().Slice(
           0U, static_cast<size_t>(merged_tokens) * v.projector_hidden_size * elem)},
      {"image_embedding", ws.embedding->view().Slice(
                              0U, static_cast<size_t>(merged_tokens) * v.projection_size * elem)},
  };
  return true;
}

bool AlpamayoExecutor::BuildLanguageBindings(const int32_t token_count, const bool is_decode,
                                             const bool is_verify,
                                             OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF_LOG(bindings == nullptr || context_ == nullptr || token_count <= 0, false,
                         ERROR, "Invalid Alpamayo language graph bindings");
  const auto &t = model_.data().model_config.text;
  OMNI_RETURN_VAL_IF_LOG(t.mrope_sections.size() < 3U, false, ERROR,
                         "Alpamayo requires three M-RoPE sections");
  const auto &ws = context_->language_workspaces;
  const size_t elem = RuntimeElementSize();
  const bool is_dynamic_pos = is_decode || is_verify;
  const int32_t sample_rows = is_verify ? token_count : 1;
  const int32_t tap_count = model_.dflash2_model() != nullptr
                                ? static_cast<int32_t>(
                                      model_.dflash2_model()->config().target_layer_ids.size())
                                : 0;

  *bindings = MakeOperatorGraphBindings([this](const std::string &name) { return View(name); });
  bindings->values = {
      {"tokens", token_count},
      {"sample_rows", sample_rows},
      {"language_layers", t.layer_count},
      {"hidden_size", t.hidden_size},
      {"query_size", t.query_head_count * t.head_size},
      {"kv_size", t.key_value_head_count * t.head_size},
      {"ffn_size", t.feed_forward_size},
      {"query_heads", t.query_head_count},
      {"kv_heads", t.key_value_head_count},
      {"head_size", t.head_size},
      {"capacity", state_.cache_capacity},
      {"start_position", is_dynamic_pos ? 0 : state_.used_token_count},
      {"cached_tokens",
       is_dynamic_pos ? state_.cache_capacity : token_count + state_.used_token_count},
      {"epsilon", t.rms_norm_epsilon},
      {"rope_base", t.rope_frequency_base},
      {"rope_t", t.mrope_sections[0]},
      {"rope_h", t.mrope_sections[1]},
      {"rope_w", t.mrope_sections[2]},
      {"vocabulary", t.vocabulary_size},
      {"hidden_values", static_cast<uint64_t>(token_count) * t.hidden_size},
      {"ffn_values", static_cast<uint64_t>(token_count) * t.feed_forward_size},
      {"is_decode", is_decode},
      {"is_tapped", false},
      {"tap_index", 0},
      {"tap_count", tap_count > 0 ? tap_count : 1},
      {"tapped_hidden", ws.tapped_hidden != nullptr ? ws.tapped_hidden->view()
                                                    : backend::DeviceView{}},
      {"token_input", is_decode ? ws.sample->view() : ws.tokens->view()},
      {"hidden", ws.hidden->view()},
      {"normalized", ws.normalized->view()},
      {"query", ws.query->view()},
      {"key", ws.key->view()},
      {"query_rotated", ws.query_rotated->view()},
      {"key_rotated", ws.key_rotated->view()},
      {"value", ws.value->view()},
      {"positions", ws.positions->view()},
      {"attention", ws.attention->view()},
      {"projected", ws.projected->view()},
      {"ffn_hidden", ws.ffn_hidden->view()},
      {"logits", ws.logits->view()},
      {"sample", ws.sample->view()},
      {"decode_partials", is_decode ? ws.decode_partials->view() : backend::DeviceView{}},
      {"cache_position", state_.decode_cache_position->view()},
      {"attention_position",
       is_dynamic_pos ? state_.decode_cache_position->view() : backend::DeviceView{}},
      {"output_weight", View(model_.output_weight_name())},
  };
  const size_t row_bytes = static_cast<size_t>(t.hidden_size) * elem;
  bindings->values["sample_hidden"] =
      is_verify
          ? ws.hidden->view().Slice(0U, static_cast<size_t>(token_count) * row_bytes)
          : ws.hidden->view().Slice(static_cast<size_t>(token_count - 1) * row_bytes, row_bytes);
  return true;
}

bool AlpamayoExecutor::BindLanguageLayer(const std::string &variable, const int32_t layer,
                                         OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF(bindings == nullptr || context_ == nullptr, false);
  if (variable != "layer") {
    return true;
  }
  const auto &t = model_.data().model_config.text;
  OMNI_RETURN_VAL_IF(layer < 0 || layer >= t.layer_count, false);
  const size_t cache_bytes = static_cast<size_t>(state_.cache_capacity) *
                             t.key_value_head_count * t.head_size * RuntimeElementSize();
  bindings->values["key_cache"] =
      state_.key_cache->view().Slice(static_cast<size_t>(layer) * cache_bytes, cache_bytes);
  bindings->values["value_cache"] =
      state_.value_cache->view().Slice(static_cast<size_t>(layer) * cache_bytes, cache_bytes);
  int32_t tap_index = -1;
  if (model_.dflash2_model() != nullptr && context_->language_workspaces.tapped_hidden != nullptr) {
    tap_index = model_.dflash2_model()->FindTapIndex(layer);
  }
  bindings->values["is_tapped"] = (tap_index >= 0);
  bindings->values["tap_index"] = tap_index >= 0 ? tap_index : 0;
  return true;
}

bool AlpamayoExecutor::BuildBatchedLanguageBindings(const int32_t batch_count,
                                                    OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF_LOG(bindings == nullptr || context_ == nullptr || batch_count <= 0, false,
                         ERROR, "Invalid Alpamayo batched language graph bindings");
  const auto &t = model_.data().model_config.text;
  const auto &tr = model_.data().model_config.traj_ids;
  const auto &lw = context_->language_workspaces;
  const auto &bw = context_->batched_cot_workspaces;
  OMNI_RETURN_VAL_IF(bw.suffix_key_cache == nullptr || bw.tokens == nullptr, false);
  const int32_t masked_eos = (t.eos_token_id != tr.future_start) ? t.eos_token_id : -1;

  *bindings = MakeOperatorGraphBindings([this](const std::string &name) { return View(name); });
  bindings->values = {
      {"batch_count", batch_count},
      {"language_layers", t.layer_count},
      {"hidden_size", t.hidden_size},
      {"query_size", t.query_head_count * t.head_size},
      {"kv_size", t.key_value_head_count * t.head_size},
      {"ffn_size", t.feed_forward_size},
      {"query_heads", t.query_head_count},
      {"kv_heads", t.key_value_head_count},
      {"head_size", t.head_size},
      {"capacity", state_.cache_capacity},
      {"max_suffix_tokens", bw.max_suffix_tokens},
      {"epsilon", t.rms_norm_epsilon},
      {"rope_base", t.rope_frequency_base},
      {"rope_t", t.mrope_sections[0]},
      {"rope_h", t.mrope_sections[1]},
      {"rope_w", t.mrope_sections[2]},
      {"vocabulary", t.vocabulary_size},
      {"batched_hidden_values", static_cast<uint64_t>(batch_count) * t.hidden_size},
      {"batched_ffn_values", static_cast<uint64_t>(batch_count) * t.feed_forward_size},
      {"batched_tokens", bw.tokens->view()},
      {"batched_positions", bw.positions->view()},
      {"batched_prefix_length", bw.prefix_length->view()},
      {"batched_suffix_step", bw.suffix_step->view()},
      {"batched_logits", bw.logits->view()},
      {"sampling_params", bw.sampling_params->view()},
      {"seed_buffer", bw.seed_buffer->view()},
      {"masked_eos_id", masked_eos},
      {"mask_start_0", tr.history_id0},
      {"mask_end_0", tr.history_id0 + tr.history_vocab_size},
      {"mask_start_1", tr.future_id0},
      {"mask_end_1", tr.future_id0 + tr.future_vocab_size},
      {"hidden", lw.hidden->view()},
      {"normalized", lw.normalized->view()},
      {"query", lw.query->view()},
      {"key", lw.key->view()},
      {"query_rotated", lw.query_rotated->view()},
      {"key_rotated", lw.key_rotated->view()},
      {"value", lw.value->view()},
      {"attention", lw.attention->view()},
      {"projected", lw.projected->view()},
      {"ffn_hidden", lw.ffn_hidden->view()},
      {"output_weight", View(model_.output_weight_name())},
  };
  return true;
}

bool AlpamayoExecutor::BindBatchedLanguageLayer(const std::string &variable, const int32_t layer,
                                                OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF(bindings == nullptr || context_ == nullptr, false);
  if (variable != "layer") {
    return true;
  }
  const auto &t = model_.data().model_config.text;
  const auto &bw = context_->batched_cot_workspaces;
  OMNI_RETURN_VAL_IF(layer < 0 || layer >= t.layer_count, false);
  const size_t elem = RuntimeElementSize();
  const size_t kv_size = static_cast<size_t>(t.key_value_head_count) * t.head_size;
  const size_t prefix_layer_bytes = static_cast<size_t>(state_.cache_capacity) * kv_size * elem;
  const size_t suffix_layer_bytes =
      static_cast<size_t>(bw.allocated_batch) * bw.max_suffix_tokens * kv_size * elem;
  bindings->values["key_cache"] =
      state_.key_cache->view().Slice(static_cast<size_t>(layer) * prefix_layer_bytes,
                                     prefix_layer_bytes);
  bindings->values["value_cache"] =
      state_.value_cache->view().Slice(static_cast<size_t>(layer) * prefix_layer_bytes,
                                       prefix_layer_bytes);
  bindings->values["suffix_key_cache"] =
      bw.suffix_key_cache->view().Slice(static_cast<size_t>(layer) * suffix_layer_bytes,
                                        suffix_layer_bytes);
  bindings->values["suffix_value_cache"] =
      bw.suffix_value_cache->view().Slice(static_cast<size_t>(layer) * suffix_layer_bytes,
                                          suffix_layer_bytes);
  return true;
}

bool AlpamayoExecutor::BuildExpertBindings(const float timestep, const float dt,
                                           OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF_LOG(bindings == nullptr || context_ == nullptr, false, ERROR,
                         "Invalid Alpamayo expert graph bindings");
  const auto &t = model_.data().model_config.text;
  const auto &e = model_.data().model_config.expert;
  const auto &a = model_.data().model_config.action_space;
  const int32_t n_tokens = a.num_waypoints;
  const int32_t fourier_dim = (a.action_dim + 1) * e.action_in_num_fourier_feats;
  const auto &ws = context_->expert_workspaces;

  *bindings = MakeOperatorGraphBindings([this](const std::string &name) { return View(name); });
  bindings->values = {
      {"expert_tokens", n_tokens},
      {"expert_action_dim", a.action_dim},
      {"expert_action_values", static_cast<uint64_t>(n_tokens) * a.action_dim},
      {"expert_fourier_feats", e.action_in_num_fourier_feats},
      {"expert_fourier_dim", fourier_dim},
      {"expert_max_freq", e.action_in_max_freq},
      {"expert_timestep", timestep},
      {"expert_dt", dt},
      {"expert_layers", e.layer_count},
      {"expert_hidden_size", e.hidden_size},
      {"expert_hidden_values", static_cast<uint64_t>(n_tokens) * e.hidden_size},
      {"expert_query_size", e.query_head_count * e.head_size},
      {"expert_kv_size", e.key_value_head_count * e.head_size},
      {"expert_query_heads", e.query_head_count},
      {"expert_kv_heads", e.key_value_head_count},
      {"expert_head_size", e.head_size},
      {"expert_ffn_size", e.feed_forward_size},
      {"expert_ffn_values", static_cast<uint64_t>(n_tokens) * e.feed_forward_size},
      {"expert_epsilon", e.rms_norm_epsilon},
      {"expert_rope_base", e.rope_frequency_base},
      {"rope_t", t.mrope_sections[0]},
      {"rope_h", t.mrope_sections[1]},
      {"rope_w", t.mrope_sections[2]},
      {"capacity", state_.cache_capacity},
      {"expert_cache_position", ws.cache_position->view()},
      {"expert_action", ws.action->view()},
      {"expert_fourier", ws.fourier->view()},
      {"expert_hidden", ws.hidden->view()},
      {"expert_normalized", ws.normalized->view()},
      {"expert_query", ws.query->view()},
      {"expert_key", ws.key->view()},
      {"expert_query_rotated", ws.query_rotated->view()},
      {"expert_key_rotated", ws.key_rotated->view()},
      {"expert_value", ws.value->view()},
      {"expert_positions", ws.positions->view()},
      {"expert_attention", ws.attention->view()},
      {"expert_projected", ws.projected->view()},
      {"expert_ffn_hidden", ws.ffn_hidden->view()},
      {"expert_velocity", ws.velocity->view()},
  };
  return true;
}

bool AlpamayoExecutor::BindExpertLayer(const std::string &variable, const int32_t layer,
                                       OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF(bindings == nullptr || context_ == nullptr, false);
  if (variable != "expert_layer") {
    return true;
  }
  const auto &e = model_.data().model_config.expert;
  OMNI_RETURN_VAL_IF(layer < 0 || layer >= e.layer_count, false);
  const size_t cache_bytes = static_cast<size_t>(state_.cache_capacity) *
                             e.key_value_head_count * e.head_size * RuntimeElementSize();
  bindings->values["key_cache"] =
      state_.key_cache->view().Slice(static_cast<size_t>(layer) * cache_bytes, cache_bytes);
  bindings->values["value_cache"] =
      state_.value_cache->view().Slice(static_cast<size_t>(layer) * cache_bytes, cache_bytes);
  return true;
}

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime

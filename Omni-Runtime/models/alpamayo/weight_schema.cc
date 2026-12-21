#include "Omni-Runtime/models/alpamayo/weight_schema.h"

#include <cstdint>
#include <utility>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {
namespace {

AlpamayoVariant ParseVariant(const std::string &variant_name) {
  if (variant_name == "alpamayo2_edge") {
    return AlpamayoVariant::kAlpamayo2Edge;
  }
  if (variant_name == "alpamayo2_super") {
    return AlpamayoVariant::kAlpamayo2Super;
  }
  if (variant_name == "alpamayo1_5") {
    return AlpamayoVariant::kAlpamayo15;
  }
  return AlpamayoVariant::kUnknown;
}

AlpamayoActivation ParseActivation(const std::string &activation_name) {
  return activation_name == "relu2" ? AlpamayoActivation::kRelu2 : AlpamayoActivation::kSwiGlu;
}

} // namespace

bool AlpamayoWeightSchema::Build(const util::GGUFSerializer &serializer) {
  error_message_.clear();
  weights_.clear();
  output_weight_name_.clear();
  AlpamayoConfig config;
  OMNI_RETURN_VAL_IF(!ParseMetadata(serializer, &config), false);
  model_config_ = config;
  OMNI_RETURN_VAL_IF(!BuildVisionWeights(serializer, config) ||
                         !BuildTextWeights(serializer, config) ||
                         !BuildExpertWeights(serializer, config),
                     false);
  return true;
}

bool AlpamayoWeightSchema::ParseMetadata(const util::GGUFSerializer &serializer,
                                         AlpamayoConfig *const config) {
  OMNI_RETURN_VAL_IF(config == nullptr, SetError("Alpamayo config output is null"));
  std::string architecture;
  OMNI_RETURN_VAL_IF(!serializer.GetMetadata("general.architecture", &architecture) ||
                         architecture != "alpamayo",
                     SetError("GGUF architecture is not alpamayo"));

  serializer.GetMetadata("alpamayo.variant", &config->variant_name);
  config->variant = ParseVariant(config->variant_name);
  OMNI_RETURN_VAL_IF(config->variant == AlpamayoVariant::kUnknown,
                     SetError("unsupported Alpamayo variant: " + config->variant_name));
  serializer.GetMetadata("alpamayo.include_camera_ids", &config->include_camera_ids);

  std::string text_act;
  if (serializer.GetMetadata("alpamayo.text.hidden_act", &text_act)) {
    config->text.activation = ParseActivation(text_act);
  }
  std::string expert_act;
  if (serializer.GetMetadata("alpamayo.expert.hidden_act", &expert_act)) {
    config->expert.activation = ParseActivation(expert_act);
  }

  auto &t = config->text;
  OMNI_RETURN_VAL_IF(
      !serializer.GetIntegerMetadata("alpamayo.context_length", &t.context_length) ||
          !serializer.GetIntegerMetadata("alpamayo.block_count", &t.layer_count) ||
          !serializer.GetIntegerMetadata("alpamayo.embedding_length", &t.hidden_size) ||
          !serializer.GetIntegerMetadata("alpamayo.feed_forward_length", &t.feed_forward_size) ||
          !serializer.GetIntegerMetadata("alpamayo.vocab_size", &t.vocabulary_size) ||
          !serializer.GetIntegerMetadata("alpamayo.attention.head_count", &t.query_head_count) ||
          !serializer.GetIntegerMetadata("alpamayo.attention.head_count_kv",
                                         &t.key_value_head_count) ||
          !serializer.GetIntegerMetadata("alpamayo.attention.key_length", &t.head_size) ||
          !serializer.GetFloatMetadata("alpamayo.attention.layer_norm_rms_epsilon",
                                       &t.rms_norm_epsilon) ||
          !serializer.GetFloatMetadata("alpamayo.rope.freq_base", &t.rope_frequency_base) ||
          !serializer.GetMetadataArray("alpamayo.rope.dimension_sections", &t.mrope_sections) ||
          t.mrope_sections.size() < 3U,
      SetError("Alpamayo text metadata is incomplete"));
  serializer.GetIntegerMetadata("alpamayo.bos_token_id", &t.bos_token_id);
  serializer.GetIntegerMetadata("alpamayo.eos_token_id", &t.eos_token_id);
  serializer.GetIntegerMetadata("alpamayo.pad_token_id", &t.pad_token_id);
  serializer.GetIntegerMetadata("alpamayo.image_token_id", &t.image_token_id);
  serializer.GetIntegerMetadata("alpamayo.video_token_id", &t.video_token_id);
  serializer.GetIntegerMetadata("alpamayo.vision_start_token_id", &t.vision_start_token_id);
  serializer.GetIntegerMetadata("alpamayo.vision_end_token_id", &t.vision_end_token_id);

  auto &v = config->vision;
  OMNI_RETURN_VAL_IF(
      !serializer.GetIntegerMetadata("alpamayo.vision.block_count", &v.layer_count) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.embedding_length", &v.hidden_size) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.feed_forward_length",
                                         &v.feed_forward_size) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.attention.head_count", &v.head_count) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.attention.key_length", &v.head_size) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.patch_size", &v.patch_size) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.num_patches", &v.num_patches) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.position_grid_size",
                                         &v.position_grid_size) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.spatial_merge_size",
                                         &v.spatial_merge_size) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.projector_hidden_size",
                                         &v.projector_hidden_size) ||
          !serializer.GetIntegerMetadata("alpamayo.vision.projection_dim", &v.projection_size) ||
          !serializer.GetFloatMetadata("alpamayo.vision.attention.layer_norm_epsilon",
                                       &v.layer_norm_epsilon),
      SetError("Alpamayo vision metadata is incomplete"));
  serializer.GetIntegerMetadata("alpamayo.vision.min_pixels", &v.min_pixels);
  serializer.GetIntegerMetadata("alpamayo.vision.max_pixels", &v.max_pixels);

  auto &e = config->expert;
  OMNI_RETURN_VAL_IF(
      !serializer.GetIntegerMetadata("alpamayo.expert.block_count", &e.layer_count) ||
          !serializer.GetIntegerMetadata("alpamayo.expert.embedding_length", &e.hidden_size) ||
          !serializer.GetIntegerMetadata("alpamayo.expert.feed_forward_length",
                                         &e.feed_forward_size) ||
          !serializer.GetIntegerMetadata("alpamayo.expert.attention.head_count",
                                         &e.query_head_count) ||
          !serializer.GetIntegerMetadata("alpamayo.expert.attention.head_count_kv",
                                         &e.key_value_head_count) ||
          !serializer.GetIntegerMetadata("alpamayo.expert.attention.key_length", &e.head_size) ||
          !serializer.GetFloatMetadata("alpamayo.expert.attention.layer_norm_rms_epsilon",
                                       &e.rms_norm_epsilon) ||
          !serializer.GetFloatMetadata("alpamayo.expert.rope.freq_base", &e.rope_frequency_base) ||
          !serializer.GetIntegerMetadata("alpamayo.expert.action_in.hidden_size",
                                         &e.action_in_hidden_size) ||
          !serializer.GetIntegerMetadata("alpamayo.expert.action_in.num_enc_layers",
                                         &e.action_in_num_enc_layers) ||
          !serializer.GetIntegerMetadata("alpamayo.expert.action_in.num_fourier_feats",
                                         &e.action_in_num_fourier_feats) ||
          !serializer.GetFloatMetadata("alpamayo.expert.action_in.max_freq",
                                       &e.action_in_max_freq),
      SetError("Alpamayo expert metadata is incomplete"));
  serializer.GetIntegerMetadata("alpamayo.expert.diffusion.num_inference_steps",
                                &e.num_inference_steps);
  serializer.GetMetadata("alpamayo.expert.non_causal_attention", &e.is_non_causal_attention);
  OMNI_RETURN_VAL_IF(e.layer_count != t.layer_count ||
                         e.key_value_head_count != t.key_value_head_count ||
                         e.head_size != t.head_size,
                     SetError("Alpamayo VLM and expert must share KV cache geometry"));

  auto &a = config->action_space;
  serializer.GetMetadata("alpamayo.action_space.use_course_heading", &a.use_course_heading);
  serializer.GetIntegerMetadata("alpamayo.action_space.n_waypoints", &a.num_waypoints);
  serializer.GetIntegerMetadata("alpamayo.action_space.action_dim", &a.action_dim);
  serializer.GetFloatMetadata("alpamayo.action_space.dt", &a.dt_seconds);
  serializer.GetFloatMetadata("alpamayo.action_space.accel_mean", &a.accel_mean_mps2);
  serializer.GetFloatMetadata("alpamayo.action_space.accel_std", &a.accel_std_mps2);
  serializer.GetFloatMetadata("alpamayo.action_space.accel_min", &a.accel_min_mps2);
  serializer.GetFloatMetadata("alpamayo.action_space.accel_max", &a.accel_max_mps2);
  serializer.GetFloatMetadata("alpamayo.action_space.curvature_mean", &a.curvature_mean_inv_m);
  serializer.GetFloatMetadata("alpamayo.action_space.curvature_std", &a.curvature_std_inv_m);
  serializer.GetFloatMetadata("alpamayo.action_space.curvature_min", &a.curvature_min_inv_m);
  serializer.GetFloatMetadata("alpamayo.action_space.curvature_max", &a.curvature_max_inv_m);
  serializer.GetFloatMetadata("alpamayo.action_space.slip_gradient", &a.slip_gradient_rad_per_mps2);
  serializer.GetFloatMetadata("alpamayo.action_space.v_lambda", &a.v_lambda);
  serializer.GetFloatMetadata("alpamayo.action_space.v_ridge", &a.v_ridge);
  serializer.GetFloatMetadata("alpamayo.action_space.theta_lambda", &a.theta_lambda);
  serializer.GetFloatMetadata("alpamayo.action_space.theta_ridge", &a.theta_ridge);

  auto &tr = config->traj_ids;
  serializer.GetIntegerMetadata("alpamayo.traj.history_id0", &tr.history_id0);
  serializer.GetIntegerMetadata("alpamayo.traj.history_vocab_size", &tr.history_vocab_size);
  serializer.GetIntegerMetadata("alpamayo.traj.future_id0", &tr.future_id0);
  serializer.GetIntegerMetadata("alpamayo.traj.future_vocab_size", &tr.future_vocab_size);
  serializer.GetIntegerMetadata("alpamayo.traj.history_start", &tr.history_start);
  serializer.GetIntegerMetadata("alpamayo.traj.history_end", &tr.history_end);
  serializer.GetIntegerMetadata("alpamayo.traj.history_pad", &tr.history_pad);
  serializer.GetIntegerMetadata("alpamayo.traj.future_start", &tr.future_start);
  serializer.GetIntegerMetadata("alpamayo.traj.future_end", &tr.future_end);
  serializer.GetIntegerMetadata("alpamayo.traj.future_pad", &tr.future_pad);
  serializer.GetIntegerMetadata("alpamayo.traj.tokens_per_history_traj",
                                &tr.tokens_per_history_traj);
  serializer.GetIntegerMetadata("alpamayo.traj.tokens_per_future_traj", &tr.tokens_per_future_traj);
  return true;
}

bool AlpamayoWeightSchema::BuildVisionWeights(const util::GGUFSerializer &serializer,
                                              const AlpamayoConfig &config) {
  const auto &v = config.vision;
  const uint64_t patch_dim = static_cast<uint64_t>(v.patch_size) * v.patch_size * 3U;
  const uint64_t hidden = static_cast<uint64_t>(v.hidden_size);
  const uint64_t ffn = static_cast<uint64_t>(v.feed_forward_size);
  const uint64_t merged_hidden =
      hidden * static_cast<uint64_t>(v.spatial_merge_size) * v.spatial_merge_size;
  const uint64_t proj_hidden = static_cast<uint64_t>(v.projector_hidden_size);
  const uint64_t proj_out = static_cast<uint64_t>(v.projection_size);

  const AlpamayoWeightName head_weights[] = {
      {"v.patch_embd.weight", {patch_dim, hidden}},
      {"v.patch_embd.bias", {hidden}},
      {"v.position_embd.weight", {hidden, static_cast<uint64_t>(v.num_patches)}},
      {"v.post_ln.weight", {hidden}},
      {"v.post_ln.bias", {hidden}},
      {"mm.norm.weight", {hidden}},
      {"mm.norm.bias", {hidden}},
      {"mm.0.weight", {merged_hidden, proj_hidden}},
      {"mm.0.bias", {proj_hidden}},
      {"mm.2.weight", {proj_hidden, proj_out}},
      {"mm.2.bias", {proj_out}},
  };
  for (const auto &entry : head_weights) {
    OMNI_RETURN_VAL_IF(!RegisterAndValidate(serializer, entry), false);
  }
  const AlpamayoWeightName layer_weights[] = {
      {"ln1.weight", {hidden}},        {"ln1.bias", {hidden}},
      {"attn_q.weight", {hidden, hidden}}, {"attn_q.bias", {hidden}},
      {"attn_k.weight", {hidden, hidden}}, {"attn_k.bias", {hidden}},
      {"attn_v.weight", {hidden, hidden}}, {"attn_v.bias", {hidden}},
      {"attn_out.weight", {hidden, hidden}}, {"attn_out.bias", {hidden}},
      {"ln2.weight", {hidden}},        {"ln2.bias", {hidden}},
      {"ffn_up.weight", {hidden, ffn}}, {"ffn_up.bias", {ffn}},
      {"ffn_down.weight", {ffn, hidden}}, {"ffn_down.bias", {hidden}},
  };
  for (int32_t layer = 0; layer < v.layer_count; ++layer) {
    const std::string prefix = "v.blk." + std::to_string(layer) + ".";
    for (const auto &entry : layer_weights) {
      OMNI_RETURN_VAL_IF(!RegisterAndValidate(serializer, {prefix + entry.name, entry.dimensions}),
                         false);
    }
  }
  return true;
}

bool AlpamayoWeightSchema::BuildTextWeights(const util::GGUFSerializer &serializer,
                                            const AlpamayoConfig &config) {
  const auto &t = config.text;
  const uint64_t hidden = static_cast<uint64_t>(t.hidden_size);
  const uint64_t vocab = static_cast<uint64_t>(t.vocabulary_size);
  const uint64_t query = static_cast<uint64_t>(t.query_head_count) * t.head_size;
  const uint64_t kv = static_cast<uint64_t>(t.key_value_head_count) * t.head_size;
  const uint64_t ffn = static_cast<uint64_t>(t.feed_forward_size);

  OMNI_RETURN_VAL_IF(!RegisterAndValidate(serializer, {"token_embd.weight", {hidden, vocab}}) ||
                         !RegisterAndValidate(serializer, {"output_norm.weight", {hidden}}),
                     false);
  output_weight_name_ =
      serializer.HasTensor("output.weight") ? "output.weight" : "token_embd.weight";
  if (output_weight_name_ == "output.weight") {
    OMNI_RETURN_VAL_IF(!RegisterAndValidate(serializer, {"output.weight", {hidden, vocab}}), false);
  }

  for (int32_t layer = 0; layer < t.layer_count; ++layer) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    const AlpamayoWeightName layer_weights[] = {
        {prefix + "attn_norm.weight", {hidden}},
        {prefix + "attn_q.weight", {hidden, query}},
        {prefix + "attn_k.weight", {hidden, kv}},
        {prefix + "attn_v.weight", {hidden, kv}},
        {prefix + "attn_output.weight", {query, hidden}},
        {prefix + "ffn_norm.weight", {hidden}},
        {prefix + "ffn_up.weight", {hidden, ffn}},
        {prefix + "ffn_down.weight", {ffn, hidden}},
    };
    for (const auto &entry : layer_weights) {
      OMNI_RETURN_VAL_IF(!RegisterAndValidate(serializer, entry), false);
    }
    if (t.activation == AlpamayoActivation::kSwiGlu) {
      OMNI_RETURN_VAL_IF(
          !RegisterAndValidate(serializer, {prefix + "ffn_gate.weight", {hidden, ffn}}), false);
    }
  }
  return true;
}

bool AlpamayoWeightSchema::BuildExpertWeights(const util::GGUFSerializer &serializer,
                                              const AlpamayoConfig &config) {
  const auto &e = config.expert;
  if (!e.is_enabled) {
    return true;
  }
  const uint64_t hidden = static_cast<uint64_t>(e.hidden_size);
  const uint64_t query = static_cast<uint64_t>(e.query_head_count) * e.head_size;
  const uint64_t kv = static_cast<uint64_t>(e.key_value_head_count) * e.head_size;
  const uint64_t ffn = static_cast<uint64_t>(e.feed_forward_size);
  const uint64_t action_dim = static_cast<uint64_t>(config.action_space.action_dim);
  const uint64_t fourier_dim =
      (action_dim + 1U) * static_cast<uint64_t>(e.action_in_num_fourier_feats);
  const uint64_t enc_hidden = static_cast<uint64_t>(e.action_in_hidden_size);

  OMNI_RETURN_VAL_IF(
      !RegisterAndValidate(serializer, {"expert.in.0.weight", {fourier_dim, enc_hidden}}) ||
          !RegisterAndValidate(serializer, {"expert.in.0.bias", {enc_hidden}}),
      false);
  int32_t trunk_idx = 2;
  for (int32_t layer_idx = 0; layer_idx < e.action_in_num_enc_layers; ++layer_idx) {
    const uint64_t out_dim = layer_idx + 1 < e.action_in_num_enc_layers ? enc_hidden : hidden;
    OMNI_RETURN_VAL_IF(
        !RegisterAndValidate(serializer,
                             {"expert.in." + std::to_string(trunk_idx) + ".weight", {enc_hidden}}) ||
            !RegisterAndValidate(
                serializer, {"expert.in." + std::to_string(trunk_idx + 1) + ".weight",
                             {enc_hidden, out_dim}}) ||
            !RegisterAndValidate(
                serializer, {"expert.in." + std::to_string(trunk_idx + 1) + ".bias", {out_dim}}),
        false);
    trunk_idx += (layer_idx + 1 < e.action_in_num_enc_layers) ? 3 : 2;
  }
  OMNI_RETURN_VAL_IF(!RegisterAndValidate(serializer, {"expert.in.norm.weight", {hidden}}) ||
                         !RegisterAndValidate(serializer, {"expert.in.norm.bias", {hidden}}) ||
                         !RegisterAndValidate(serializer, {"expert.output_norm.weight", {hidden}}) ||
                         !RegisterAndValidate(serializer, {"expert.out.weight", {hidden, action_dim}}) ||
                         !RegisterAndValidate(serializer, {"expert.out.bias", {action_dim}}),
                     false);

  for (int32_t layer = 0; layer < e.layer_count; ++layer) {
    const std::string prefix = "expert.blk." + std::to_string(layer) + ".";
    const AlpamayoWeightName layer_weights[] = {
        {prefix + "attn_norm.weight", {hidden}},
        {prefix + "attn_q.weight", {hidden, query}},
        {prefix + "attn_k.weight", {hidden, kv}},
        {prefix + "attn_v.weight", {hidden, kv}},
        {prefix + "attn_output.weight", {query, hidden}},
        {prefix + "ffn_norm.weight", {hidden}},
        {prefix + "ffn_up.weight", {hidden, ffn}},
        {prefix + "ffn_down.weight", {ffn, hidden}},
    };
    for (const auto &entry : layer_weights) {
      OMNI_RETURN_VAL_IF(!RegisterAndValidate(serializer, entry), false);
    }
    if (e.activation == AlpamayoActivation::kSwiGlu) {
      OMNI_RETURN_VAL_IF(
          !RegisterAndValidate(serializer, {prefix + "ffn_gate.weight", {hidden, ffn}}), false);
    }
  }
  return true;
}

bool AlpamayoWeightSchema::RegisterAndValidate(const util::GGUFSerializer &serializer,
                                               const AlpamayoWeightName &weight) {
  const util::GGUFTensorInfo *const tensor = serializer.FindTensor(weight.name);
  OMNI_RETURN_VAL_IF(tensor == nullptr, SetError("missing GGUF tensor: " + weight.name));
  OMNI_RETURN_VAL_IF(tensor->dimensions != weight.dimensions,
                     SetError("invalid dimensions for GGUF tensor: " + weight.name));
  weights_.push_back(weight);
  return true;
}

bool AlpamayoWeightSchema::SetError(const std::string &message) {
  error_message_ = message;
  return false;
}

const AlpamayoConfig &AlpamayoWeightSchema::model_config() const {
  return model_config_;
}

const std::string &AlpamayoWeightSchema::output_weight_name() const {
  return output_weight_name_;
}

const std::vector<AlpamayoWeightName> &AlpamayoWeightSchema::weights() const {
  return weights_;
}

const std::string &AlpamayoWeightSchema::error_message() const {
  return error_message_;
}

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime

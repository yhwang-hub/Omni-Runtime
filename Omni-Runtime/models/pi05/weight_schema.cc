#include "Omni-Runtime/models/pi05/weight_schema.h"

#include <cstdint>
#include <string>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace pi05 {
namespace {

bool SetError(const std::string &message, std::string *const error_message) {
  if (error_message != nullptr) {
    *error_message = message;
  }
  return false;
}

bool ReadPositiveInt32(const util::GGUFSerializer &serializer, const std::string &key,
                       int32_t *const output, std::string *const error_message) {
  OMNI_RETURN_VAL_IF(output == nullptr, SetError("int32 output pointer is null", error_message));
  uint32_t value = 0U;
  if (!serializer.GetMetadata(key, &value) || value == 0U || value > 10000000U) {
    return SetError("Invalid or missing GGUF metadata: " + key, error_message);
  }
  *output = static_cast<int32_t>(value);
  return true;
}

bool ReadPositiveFloat(const util::GGUFSerializer &serializer, const std::string &key,
                       float *const output, std::string *const error_message) {
  OMNI_RETURN_VAL_IF(output == nullptr, SetError("float output pointer is null", error_message));
  float value = 0.0F;
  if (!serializer.GetMetadata(key, &value) || value <= 0.0F) {
    return SetError("Invalid or missing GGUF float metadata: " + key, error_message);
  }
  *output = value;
  return true;
}

PiNormMode ParseNormMode(const std::string &mode_name) {
  if (mode_name == "MEAN_STD") {
    return PiNormMode::kMeanStd;
  }
  if (mode_name == "QUANTILES") {
    return PiNormMode::kQuantiles;
  }
  return PiNormMode::kIdentity;
}

void ReadOptionalFloatArray(const util::GGUFSerializer &serializer, const std::string &key,
                            std::vector<float> *const output) {
  if (output == nullptr || !serializer.HasMetadata(key)) {
    return;
  }
  std::vector<float> values;
  if (serializer.GetMetadataArray(key, &values)) {
    *output = std::move(values);
  }
}

void AddSpec(const std::string &name, const std::vector<uint64_t> &dimensions,
             const bool is_float32_on_device,
             std::vector<Pi05WeightSchema::TensorSpec> *const specs) {
  specs->push_back({name, dimensions, is_float32_on_device});
}

} // namespace

bool Pi05WeightSchema::ReadConfig(const util::GGUFSerializer &serializer,
                                  Pi05ModelConfig *const config,
                                  std::string *const error_message) {
  OMNI_RETURN_VAL_IF(config == nullptr, SetError("config output is null", error_message));
  OMNI_RETURN_VAL_IF(!serializer.IsParsed(), SetError("GGUF file is not parsed", error_message));

  std::string arch;
  OMNI_RETURN_VAL_IF(!serializer.GetMetadata("general.architecture", &arch) || arch != "pi05",
                     SetError("GGUF architecture must be pi05, got: " + arch, error_message));

  Pi05ModelConfig parsed;
  serializer.GetMetadata("general.name", &parsed.name);
  if (!serializer.GetMetadata("pi05.variant", &parsed.variant)) {
    parsed.variant = "pi05";
  }
  if (serializer.HasMetadata("pi05.use_adarms")) {
    serializer.GetMetadata("pi05.use_adarms", &parsed.use_adarms);
  }
  if (serializer.HasMetadata("pi05.state_in_prompt")) {
    serializer.GetMetadata("pi05.state_in_prompt", &parsed.is_state_in_prompt);
  }

  // Vision config.
  OMNI_RETURN_VAL_IF(
      !ReadPositiveInt32(serializer, "pi05.vision.embedding_length", &parsed.vision.hidden_size,
                         error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vision.block_count", &parsed.vision.layer_count,
                             error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vision.feed_forward_length",
                             &parsed.vision.feed_forward_size, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vision.attention.head_count",
                             &parsed.vision.head_count, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vision.attention.key_length",
                             &parsed.vision.head_size, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vision.patch_size",
                             &parsed.vision.patch_size_pixels, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vision.image_size",
                             &parsed.vision.image_size_pixels, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vision.num_positions",
                             &parsed.vision.num_positions, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vision.projection_dim",
                             &parsed.vision.projection_size, error_message) ||
          !ReadPositiveFloat(serializer, "pi05.vision.attention.layer_norm_epsilon",
                             &parsed.vision.layer_norm_epsilon, error_message),
      false);

  // VLM config.
  OMNI_RETURN_VAL_IF(
      !ReadPositiveInt32(serializer, "pi05.vlm.embedding_length", &parsed.vlm.hidden_size,
                         error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vlm.block_count", &parsed.vlm.layer_count,
                             error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vlm.feed_forward_length",
                             &parsed.vlm.feed_forward_size, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vlm.attention.head_count", &parsed.vlm.head_count,
                             error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vlm.attention.head_count_kv",
                             &parsed.vlm.key_value_head_count, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vlm.attention.key_length", &parsed.vlm.head_size,
                             error_message) ||
          !ReadPositiveFloat(serializer, "pi05.vlm.attention.layer_norm_rms_epsilon",
                             &parsed.vlm.rms_norm_epsilon, error_message) ||
          !ReadPositiveFloat(serializer, "pi05.vlm.rope.freq_base",
                             &parsed.vlm.rope_frequency_base, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.vlm.vocab_size", &parsed.vocabulary_size,
                             error_message),
      false);

  // Action Expert config.
  OMNI_RETURN_VAL_IF(
      !ReadPositiveInt32(serializer, "pi05.expert.embedding_length", &parsed.expert.hidden_size,
                         error_message) ||
          !ReadPositiveInt32(serializer, "pi05.expert.block_count", &parsed.expert.layer_count,
                             error_message) ||
          !ReadPositiveInt32(serializer, "pi05.expert.feed_forward_length",
                             &parsed.expert.feed_forward_size, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.expert.attention.head_count",
                             &parsed.expert.head_count, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.expert.attention.head_count_kv",
                             &parsed.expert.key_value_head_count, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.expert.attention.key_length",
                             &parsed.expert.head_size, error_message) ||
          !ReadPositiveFloat(serializer, "pi05.expert.attention.layer_norm_rms_epsilon",
                             &parsed.expert.rms_norm_epsilon, error_message) ||
          !ReadPositiveFloat(serializer, "pi05.expert.rope.freq_base",
                             &parsed.expert.rope_frequency_base, error_message),
      false);

  // Shared KV geometry invariant between VLM and Action Expert.
  OMNI_RETURN_VAL_IF(
      parsed.vlm.layer_count != parsed.expert.layer_count ||
          parsed.vlm.head_count != parsed.expert.head_count ||
          parsed.vlm.key_value_head_count != parsed.expert.key_value_head_count ||
          parsed.vlm.head_size != parsed.expert.head_size,
      SetError("Pi0.5 VLM and Action Expert attention geometry mismatch", error_message));

  OMNI_RETURN_VAL_IF(
      !ReadPositiveInt32(serializer, "pi05.action_dim", &parsed.action_dim, error_message) ||
          !ReadPositiveInt32(serializer, "pi05.action_horizon", &parsed.action_horizon,
                             error_message) ||
          !ReadPositiveInt32(serializer, "pi05.max_state_dim", &parsed.max_state_dim,
                             error_message) ||
          !ReadPositiveInt32(serializer, "pi05.num_inference_steps", &parsed.num_inference_steps,
                             error_message) ||
          !ReadPositiveInt32(serializer, "pi05.tokenizer_max_length", &parsed.tokenizer_max_length,
                             error_message) ||
          !ReadPositiveFloat(serializer, "pi05.min_period", &parsed.min_period_s, error_message) ||
          !ReadPositiveFloat(serializer, "pi05.max_period", &parsed.max_period_s, error_message),
      false);

  uint32_t optional_u32 = 0U;
  if (serializer.GetMetadata("pi05.n_action_steps", &optional_u32) && optional_u32 > 0U) {
    parsed.n_action_steps = static_cast<int32_t>(optional_u32);
  }
  if (serializer.GetMetadata("pi05.state_effective_dim", &optional_u32) && optional_u32 > 0U) {
    parsed.state_effective_dim = static_cast<int32_t>(optional_u32);
  } else {
    parsed.state_effective_dim = parsed.max_state_dim;
  }
  if (serializer.GetMetadata("pi05.action_effective_dim", &optional_u32) && optional_u32 > 0U) {
    parsed.action_effective_dim = static_cast<int32_t>(optional_u32);
  } else {
    parsed.action_effective_dim = parsed.action_dim;
  }

  std::string state_mode_str;
  std::string action_mode_str;
  if (serializer.GetMetadata("pi05.state_norm_mode", &state_mode_str)) {
    parsed.norm_stats.state_mode = ParseNormMode(state_mode_str);
  }
  if (serializer.GetMetadata("pi05.action_norm_mode", &action_mode_str)) {
    parsed.norm_stats.action_mode = ParseNormMode(action_mode_str);
  }
  float norm_eps = 1.0e-8F;
  if (serializer.GetMetadata("pi05.norm_eps", &norm_eps) && norm_eps > 0.0F) {
    parsed.norm_stats.epsilon = norm_eps;
  }
  ReadOptionalFloatArray(serializer, "pi05.state.mean", &parsed.norm_stats.state_mean);
  ReadOptionalFloatArray(serializer, "pi05.state.std", &parsed.norm_stats.state_std);
  ReadOptionalFloatArray(serializer, "pi05.state.q01", &parsed.norm_stats.state_q01);
  ReadOptionalFloatArray(serializer, "pi05.state.q99", &parsed.norm_stats.state_q99);
  ReadOptionalFloatArray(serializer, "pi05.action.mean", &parsed.norm_stats.action_mean);
  ReadOptionalFloatArray(serializer, "pi05.action.std", &parsed.norm_stats.action_std);
  ReadOptionalFloatArray(serializer, "pi05.action.q01", &parsed.norm_stats.action_q01);
  ReadOptionalFloatArray(serializer, "pi05.action.q99", &parsed.norm_stats.action_q99);

  *config = std::move(parsed);
  return true;
}

bool Pi05WeightSchema::BuildTensorSpecs(const Pi05ModelConfig &config,
                                        std::vector<TensorSpec> *const specs,
                                        std::string *const error_message) {
  OMNI_RETURN_VAL_IF(specs == nullptr, SetError("tensor spec output is null", error_message));
  specs->clear();

  const uint64_t vh = static_cast<uint64_t>(config.vision.hidden_size);
  const uint64_t vf = static_cast<uint64_t>(config.vision.feed_forward_size);
  const uint64_t v_patch = static_cast<uint64_t>(config.vision.patch_size_pixels) *
                           static_cast<uint64_t>(config.vision.patch_size_pixels) * 3U;
  const uint64_t v_pos = static_cast<uint64_t>(config.vision.num_positions);

  AddSpec("vision.patch_embd.weight", {v_patch, vh}, false, specs);
  AddSpec("vision.patch_embd.bias", {vh}, false, specs);
  AddSpec("vision.position_embd.weight", {vh, v_pos}, false, specs);
  AddSpec("vision.post_ln.weight", {vh}, false, specs);
  AddSpec("vision.post_ln.bias", {vh}, false, specs);
  for (int32_t layer = 0; layer < config.vision.layer_count; ++layer) {
    const std::string p = "vision.blk." + std::to_string(layer) + ".";
    AddSpec(p + "ln1.weight", {vh}, false, specs);
    AddSpec(p + "ln1.bias", {vh}, false, specs);
    AddSpec(p + "ln2.weight", {vh}, false, specs);
    AddSpec(p + "ln2.bias", {vh}, false, specs);
    AddSpec(p + "attn_q.weight", {vh, vh}, false, specs);
    AddSpec(p + "attn_q.bias", {vh}, false, specs);
    AddSpec(p + "attn_k.weight", {vh, vh}, false, specs);
    AddSpec(p + "attn_k.bias", {vh}, false, specs);
    AddSpec(p + "attn_v.weight", {vh, vh}, false, specs);
    AddSpec(p + "attn_v.bias", {vh}, false, specs);
    AddSpec(p + "attn_out.weight", {vh, vh}, false, specs);
    AddSpec(p + "attn_out.bias", {vh}, false, specs);
    AddSpec(p + "ffn_up.weight", {vh, vf}, false, specs);
    AddSpec(p + "ffn_up.bias", {vf}, false, specs);
    AddSpec(p + "ffn_down.weight", {vf, vh}, false, specs);
    AddSpec(p + "ffn_down.bias", {vh}, false, specs);
  }

  const uint64_t lh = static_cast<uint64_t>(config.vlm.hidden_size);
  const uint64_t lf = static_cast<uint64_t>(config.vlm.feed_forward_size);
  const uint64_t lq =
      static_cast<uint64_t>(config.vlm.head_count) * static_cast<uint64_t>(config.vlm.head_size);
  const uint64_t lkv = static_cast<uint64_t>(config.vlm.key_value_head_count) *
                       static_cast<uint64_t>(config.vlm.head_size);

  AddSpec("mm.linear.weight", {vh, lh}, false, specs);
  AddSpec("mm.linear.bias", {lh}, false, specs);
  AddSpec("vlm.token_embd.weight", {lh, static_cast<uint64_t>(config.vocabulary_size)}, false,
          specs);
  AddSpec("vlm.output_norm.weight", {lh}, true, specs);
  for (int32_t layer = 0; layer < config.vlm.layer_count; ++layer) {
    const std::string p = "vlm.blk." + std::to_string(layer) + ".";
    AddSpec(p + "attn_norm.weight", {lh}, true, specs);
    AddSpec(p + "ffn_norm.weight", {lh}, true, specs);
    AddSpec(p + "attn_q.weight", {lh, lq}, false, specs);
    AddSpec(p + "attn_k.weight", {lh, lkv}, false, specs);
    AddSpec(p + "attn_v.weight", {lh, lkv}, false, specs);
    AddSpec(p + "attn_out.weight", {lq, lh}, false, specs);
    AddSpec(p + "ffn_gate.weight", {lh, lf}, false, specs);
    AddSpec(p + "ffn_up.weight", {lh, lf}, false, specs);
    AddSpec(p + "ffn_down.weight", {lf, lh}, false, specs);
  }

  const uint64_t eh = static_cast<uint64_t>(config.expert.hidden_size);
  const uint64_t ef = static_cast<uint64_t>(config.expert.feed_forward_size);
  const uint64_t eq = static_cast<uint64_t>(config.expert.head_count) *
                      static_cast<uint64_t>(config.expert.head_size);
  const uint64_t ekv = static_cast<uint64_t>(config.expert.key_value_head_count) *
                       static_cast<uint64_t>(config.expert.head_size);
  const uint64_t ad = static_cast<uint64_t>(config.action_dim);

  AddSpec("expert.action_in.weight", {ad, eh}, false, specs);
  AddSpec("expert.action_in.bias", {eh}, false, specs);
  AddSpec("expert.action_out.weight", {eh, ad}, false, specs);
  AddSpec("expert.action_out.bias", {ad}, false, specs);
  for (int32_t layer = 0; layer < config.expert.layer_count; ++layer) {
    const std::string p = "expert.blk." + std::to_string(layer) + ".";
    AddSpec(p + "attn_q.weight", {eh, eq}, false, specs);
    AddSpec(p + "attn_k.weight", {eh, ekv}, false, specs);
    AddSpec(p + "attn_v.weight", {eh, ekv}, false, specs);
    AddSpec(p + "attn_out.weight", {eq, eh}, false, specs);
    AddSpec(p + "ffn_gate.weight", {eh, ef}, false, specs);
    AddSpec(p + "ffn_up.weight", {eh, ef}, false, specs);
    AddSpec(p + "ffn_down.weight", {ef, eh}, false, specs);
  }
  return true;
}

bool Pi05WeightSchema::ValidateTensors(const util::GGUFSerializer &serializer,
                                       const std::vector<TensorSpec> &specs,
                                       std::string *const error_message) {
  for (const TensorSpec &spec : specs) {
    const util::GGUFTensorInfo *const info = serializer.FindTensor(spec.name);
    if (info == nullptr) {
      return SetError("Missing required Pi0.5 GGUF tensor: " + spec.name, error_message);
    }
    if (info->dimensions != spec.dimensions) {
      return SetError("Pi0.5 GGUF tensor shape mismatch for: " + spec.name, error_message);
    }
  }
  return true;
}

} // namespace pi05
} // namespace inference
} // namespace omni_runtime

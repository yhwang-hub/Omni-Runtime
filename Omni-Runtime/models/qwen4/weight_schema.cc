#include "Omni-Runtime/models/qwen4/weight_schema.h"

#include <cmath>
#include <limits>
#include <utility>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen4 {

bool Qwen4WeightSchema::Build(const util::GGUFSerializer &model, const util::GGUFSerializer &vision,
                              const TokenizerModel &tokenizer) {
  error_message_.clear();
  model_config_ = Qwen4Config{};
  weights_.clear();
  OMNI_RETURN_VAL_IF(!LoadMetadata(model, vision), false);
  OMNI_RETURN_VAL_IF(tokenizer.vocabulary.empty() ||
                         tokenizer.vocabulary.size() >
                             static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                     SetError("tokenizer vocabulary is empty or exceeds int32 range"));
  model_config_.vocabulary_size = static_cast<int32_t>(tokenizer.vocabulary.size());
  const std::pair<std::string, int32_t *> special[] = {
      {"<|im_end|>", &model_config_.end_of_sequence_id},
      {"<|endoftext|>", &model_config_.end_of_text_id},
      {"<|image_pad|>", &model_config_.image_id},
  };
  for (const auto &[name, id] : special) {
    const auto token = tokenizer.special_tokens.find(name);
    OMNI_RETURN_VAL_IF(token == tokenizer.special_tokens.end(),
                       SetError("missing tokenizer special token: " + name));
    *id = token->second;
  }
  OMNI_RETURN_VAL_IF(!RegisterWeights(model) || !RegisterWeights(vision), false);
  OMNI_RETURN_VAL_IF(!DetectExpertQuantization(), false);
  OMNI_RETURN_VAL_IF(!ValidateWeights(), SetError("incompatible Qwen4 GGUF tensor registry"));
  return true;
}

bool Qwen4WeightSchema::DetectExpertQuantization() {
  const auto found = weights_.find("blk.0.ffn_gate_exps.weight");
  OMNI_RETURN_VAL_IF(found == weights_.end(),
                     SetError("missing blk.0.ffn_gate_exps.weight tensor"));
  if (found->second.type == util::GGUFTensorType::NVFP4) {
    model_config_.expert_quantization = ExpertQuantization::kNvfp4;
    return true;
  }
  if (found->second.type == util::GGUFTensorType::FP8_E4M3) {
    OMNI_RETURN_VAL_IF(model_config_.hidden_size % 128 != 0 ||
                           model_config_.expert_feed_forward_size % 128 != 0,
                       SetError("FP8 block-128 experts require dimensions divisible by 128"));
    model_config_.expert_quantization = ExpertQuantization::kFp8Block128;
    return true;
  }
  return SetError("unsupported Qwen4 MoE expert tensor quantization type");
}

bool Qwen4WeightSchema::LoadMetadata(const util::GGUFSerializer &model,
                                     const util::GGUFSerializer &vision) {
  auto &c = model_config_;
  auto &v = c.vision;
  std::string architecture;
  std::string projector;
  OMNI_RETURN_VAL_IF(
      !model.GetMetadata("general.architecture", &architecture) || architecture != "qwen4" ||
          !vision.GetMetadata("clip.projector_type", &projector) || projector != "qwen3vl_merger",
      SetError("expected qwen4 language and qwen3vl_merger vision GGUFs"));
  int32_t ple_vocab = 0;
  const std::pair<std::string, int32_t *> integers[] = {
      {"block_count", &c.layer_count},
      {"embedding_length", &c.hidden_size},
      {"expert_count", &c.expert_count},
      {"expert_used_count", &c.expert_used_count},
      {"expert_feed_forward_length", &c.expert_feed_forward_size},
      {"expert_shared_feed_forward_length", &c.shared_expert_feed_forward_size},
      {"hc_count", &c.hc_count},
      {"hc_lowrank", &c.hc_lowrank},
      {"attention.head_count", &c.query_head_count},
      {"attention.head_count_kv", &c.key_value_head_count},
      {"attention.key_length", &c.head_size},
      {"rope.dimension_count", &c.rotary_size},
      {"ssm.conv_kernel", &c.convolution_size},
      {"ssm.state_size", &c.recurrent_head_size},
      {"ssm.group_count", &c.recurrent_key_heads},
      {"ssm.time_step_rank", &c.recurrent_value_heads},
      {"full_attention_interval", &c.full_attention_interval},
      {"qsa.indexer_n_heads", &c.qsa_indexer_n_heads},
      {"qsa.indexer_kv_heads", &c.qsa_indexer_kv_heads},
      {"qsa.indexer_head_dim", &c.qsa_indexer_head_dim},
      {"qsa.indexer_budget", &c.qsa_indexer_budget},
      {"qsa.indexer_compress_ratio", &c.qsa_indexer_compress_ratio},
      {"ple.embed_dim", &c.ple_embed_dim},
      {"ple.ngram_size", &c.ple_ngram_size},
      {"ple.heads_per_ngram", &c.ple_heads_per_ngram},
      {"ple.conv_kernel", &c.ple_conv_kernel},
      {"ple.vocab_size", &ple_vocab},
  };
  for (const auto &[key, output] : integers) {
    OMNI_RETURN_VAL_IF(!model.GetIntegerMetadata("qwen4." + key, output) || *output <= 0,
                       SetError("missing or invalid GGUF metadata: qwen4." + key));
  }
  c.ple_vocab_size = static_cast<uint64_t>(ple_vocab);
  c.feed_forward_size = c.expert_feed_forward_size;
  OMNI_RETURN_VAL_IF(
      !model.GetMetadata("qwen4.rope.freq_base", &c.rope_frequency_base) ||
          !model.GetMetadata("qwen4.attention.layer_norm_rms_epsilon", &c.rms_norm_epsilon) ||
          !model.GetMetadataArray("qwen4.rope.dimension_sections", &c.mrope_sections) ||
          c.mrope_sections.size() != 4U || c.mrope_sections[3] != 0 ||
          c.mrope_sections[0] + c.mrope_sections[1] + c.mrope_sections[2] != c.rotary_size / 2 ||
          c.rotary_size > c.head_size || c.rotary_size % 2 != 0 ||
          !std::isfinite(c.rope_frequency_base) || c.rope_frequency_base <= 0.0F ||
          !std::isfinite(c.rms_norm_epsilon) || c.rms_norm_epsilon <= 0.0F ||
          c.query_head_count % c.key_value_head_count != 0 ||
          c.recurrent_value_heads % c.recurrent_key_heads != 0 || c.hidden_size % 64 != 0 ||
          c.expert_feed_forward_size % 64 != 0 || c.hc_count <= 0 || c.ple_ngram_size < 2 ||
          c.ple_embed_dim % c.ple_total_heads() != 0,
      SetError("unsupported qwen4 model dimensions"));
  OMNI_RETURN_VAL_IF(
      !model.GetMetadataArray("qwen4.attention.recurrent_layers", &c.recurrent_layers) ||
          c.recurrent_layers.size() != static_cast<size_t>(c.layer_count),
      SetError("invalid qwen4 recurrent layer map"));
  if (model.HasMetadata("qwen4.ple.layer_ids")) {
    OMNI_RETURN_VAL_IF(!model.GetMetadataArray("qwen4.ple.layer_ids", &c.ple_layer_ids),
                       SetError("invalid qwen4 ple.layer_ids"));
  }
  OMNI_RETURN_VAL_IF(!qwen3::LoadVisionMetadata(vision, &v) || v.image_size <= 0 ||
                         v.patch_size <= 0 || v.hidden_size <= 0 || v.feed_forward_size <= 0 ||
                         v.layer_count <= 0 || v.head_count <= 0 || v.projection_size <= 0 ||
                         v.merge_size <= 0 || v.projection_size != c.hidden_size,
                     SetError("missing or invalid vision metadata"));
  return true;
}

bool Qwen4WeightSchema::RegisterWeights(const util::GGUFSerializer &serializer) {
  for (const auto &tensor : serializer.model().tensors) {
    const auto type = static_cast<util::GGUFTensorType>(tensor.type_id);
    OMNI_RETURN_VAL_IF(
        type != util::GGUFTensorType::FLOAT32 && type != util::GGUFTensorType::FLOAT16 &&
            type != util::GGUFTensorType::BFLOAT16 && type != util::GGUFTensorType::INT64 &&
            type != util::GGUFTensorType::NVFP4 && type != util::GGUFTensorType::FP8_E4M3,
        SetError("unsupported GGUF tensor type for " + tensor.name));
    OMNI_RETURN_VAL_IF(weights_.contains(tensor.name),
                       SetError("duplicate model/vision tensor name: " + tensor.name));
    OMNI_RETURN_VAL_IF(!tensor.has_known_storage_size,
                       SetError("unknown GGUF storage size: " + tensor.name));
    WeightStorage weight;
    weight.type = type;
    weight.dimensions = tensor.dimensions;
    weights_.emplace(tensor.name, std::move(weight));
  }
  return true;
}

bool Qwen4WeightSchema::ValidateWeights() const {
  const auto &c = model_config_;
  const auto check = [this](const std::string &name, const std::vector<uint64_t> &shape,
                            const util::GGUFTensorType expected_type) {
    const auto found = weights_.find(name);
    OMNI_RETURN_VAL_IF_LOG(found == weights_.end() || found->second.dimensions != shape ||
                               found->second.type != expected_type,
                           false, ERROR, "Missing or incompatible Qwen4 tensor: " << name);
    return true;
  };
  const uint64_t hidden = static_cast<uint64_t>(c.hidden_size);
  const uint64_t hc_hidden = static_cast<uint64_t>(c.hc_hidden_size());
  const uint64_t hc_lowrank = static_cast<uint64_t>(c.hc_lowrank);
  const uint64_t hc_count = static_cast<uint64_t>(c.hc_count);
  const uint64_t vocab = static_cast<uint64_t>(c.vocabulary_size);
  const uint64_t experts = static_cast<uint64_t>(c.expert_count);
  const uint64_t moe_inter = static_cast<uint64_t>(c.expert_feed_forward_size);
  const uint64_t sh_inter = static_cast<uint64_t>(c.shared_expert_feed_forward_size);
  const uint64_t recurrent = static_cast<uint64_t>(c.recurrent_value_heads) * c.recurrent_head_size;
  const uint64_t qkv =
      recurrent + 2U * static_cast<uint64_t>(c.recurrent_key_heads) * c.recurrent_head_size;

  OMNI_RETURN_VAL_IF(
      !check("token_embd.weight", {hidden, vocab}, util::GGUFTensorType::BFLOAT16) ||
          !check("output.weight", {hidden, vocab}, util::GGUFTensorType::BFLOAT16) ||
          !check("output_hc.norm.weight", {hc_hidden}, util::GGUFTensorType::FLOAT32) ||
          !check("output_hc.down.weight", {hc_hidden, hc_lowrank}, util::GGUFTensorType::BFLOAT16) ||
          !check("output_hc.up.weight", {hc_lowrank, hc_hidden}, util::GGUFTensorType::BFLOAT16),
      false);

  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    for (const char *const hc : {"attn_hc.", "mlp_hc."}) {
      OMNI_RETURN_VAL_IF(
          !check(p + hc + "norm.weight", {hc_hidden}, util::GGUFTensorType::FLOAT32) ||
              !check(p + hc + "down.weight", {hc_hidden, hc_lowrank},
                     util::GGUFTensorType::BFLOAT16) ||
              !check(p + hc + "up.weight", {hc_lowrank, hc_hidden},
                     util::GGUFTensorType::BFLOAT16) ||
              !check(p + hc + "inject.weight", {hc_hidden, hc_count},
                     util::GGUFTensorType::BFLOAT16),
          false);
    }
    if (c.HasPle(layer)) {
      const uint64_t ple_dim = static_cast<uint64_t>(c.ple_embed_dim);
      const uint64_t ple_heads = static_cast<uint64_t>(c.ple_total_heads());
      const uint64_t ple_head_dim = static_cast<uint64_t>(c.ple_head_dim());
      OMNI_RETURN_VAL_IF(
          !check(p + "ple.key.weight", {ple_dim, hc_hidden}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "ple.value.weight", {ple_dim, hidden}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "ple.norm_key.weight", {hc_hidden}, util::GGUFTensorType::FLOAT32) ||
              !check(p + "ple.norm_query.weight", {hc_hidden}, util::GGUFTensorType::FLOAT32) ||
              !check(p + "ple.norm_conv.weight", {hc_hidden}, util::GGUFTensorType::FLOAT32) ||
              !check(p + "ple.conv1d.weight",
                     {static_cast<uint64_t>(c.ple_conv_kernel), hc_hidden},
                     util::GGUFTensorType::FLOAT32) ||
              !check(p + "ple.multipliers", {static_cast<uint64_t>(c.ple_ngram_size)},
                     util::GGUFTensorType::INT64) ||
              !check(p + "ple.offsets", {ple_heads}, util::GGUFTensorType::INT64) ||
              !check(p + "ple.vocab_sizes", {ple_heads}, util::GGUFTensorType::INT64) ||
              !check(p + "ple.ngram_embd.scale", {1U}, util::GGUFTensorType::FLOAT32) ||
              !check(p + "ple.ngram_embd.weight", {ple_head_dim, c.ple_vocab_size},
                     util::GGUFTensorType::FP8_E4M3),
          false);
    }
    if (c.IsRecurrent(layer)) {
      OMNI_RETURN_VAL_IF(
          !check(p + "attn_qkv.weight", {hidden, qkv}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "attn_gate.weight", {hidden, recurrent}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "ssm_alpha.weight", {hidden, static_cast<uint64_t>(c.recurrent_value_heads)},
                     util::GGUFTensorType::BFLOAT16) ||
              !check(p + "ssm_beta.weight", {hidden, static_cast<uint64_t>(c.recurrent_value_heads)},
                     util::GGUFTensorType::BFLOAT16) ||
              !check(p + "ssm_conv1d.weight",
                     {static_cast<uint64_t>(c.convolution_size), qkv},
                     util::GGUFTensorType::FLOAT32) ||
              !check(p + "ssm_a_log", {static_cast<uint64_t>(c.recurrent_value_heads)},
                     util::GGUFTensorType::FLOAT32) ||
              !check(p + "ssm_dt.bias", {static_cast<uint64_t>(c.recurrent_value_heads)},
                     util::GGUFTensorType::FLOAT32) ||
              !check(p + "ssm_norm.weight", {static_cast<uint64_t>(c.recurrent_head_size)},
                     util::GGUFTensorType::FLOAT32) ||
              !check(p + "ssm_out.weight", {recurrent, hidden}, util::GGUFTensorType::BFLOAT16),
          false);
    } else {
      const uint64_t q_size = static_cast<uint64_t>(c.query_head_count) * c.head_size;
      const uint64_t kv_size = static_cast<uint64_t>(c.key_value_head_count) * c.head_size;
      const uint64_t qsa_qk = static_cast<uint64_t>(c.qsa_indexer_n_heads + c.qsa_indexer_kv_heads) *
                              c.qsa_indexer_head_dim;
      OMNI_RETURN_VAL_IF(
          !check(p + "attn_q.weight", {hidden, 2U * q_size}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "attn_k.weight", {hidden, kv_size}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "attn_v.weight", {hidden, kv_size}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "attn_output.weight", {q_size, hidden}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "attn_q_norm.weight", {static_cast<uint64_t>(c.head_size)},
                     util::GGUFTensorType::FLOAT32) ||
              !check(p + "attn_k_norm.weight", {static_cast<uint64_t>(c.head_size)},
                     util::GGUFTensorType::FLOAT32) ||
              !check(p + "qsa_qk.weight", {hidden, qsa_qk}, util::GGUFTensorType::BFLOAT16) ||
              !check(p + "qsa_q_norm.weight", {static_cast<uint64_t>(c.qsa_indexer_head_dim)},
                     util::GGUFTensorType::FLOAT32) ||
              !check(p + "qsa_k_norm.weight", {static_cast<uint64_t>(c.qsa_indexer_head_dim)},
                     util::GGUFTensorType::FLOAT32),
          false);
    }
    const bool is_fp8_experts = c.expert_quantization == ExpertQuantization::kFp8Block128;
    const util::GGUFTensorType expert_weight_type =
        is_fp8_experts ? util::GGUFTensorType::FP8_E4M3 : util::GGUFTensorType::NVFP4;
    const std::vector<uint64_t> gate_up_scale_shape =
        is_fp8_experts ? std::vector<uint64_t>{hidden / 128U, moe_inter / 128U, experts}
                       : std::vector<uint64_t>{experts};
    const std::vector<uint64_t> down_scale_shape =
        is_fp8_experts ? std::vector<uint64_t>{moe_inter / 128U, hidden / 128U, experts}
                       : std::vector<uint64_t>{experts};
    OMNI_RETURN_VAL_IF(
        !check(p + "ffn_gate_inp.weight", {hidden, experts}, util::GGUFTensorType::BFLOAT16) ||
            !check(p + "ffn_gate_shexp.weight", {hidden, sh_inter},
                   util::GGUFTensorType::BFLOAT16) ||
            !check(p + "ffn_up_shexp.weight", {hidden, sh_inter}, util::GGUFTensorType::BFLOAT16) ||
            !check(p + "ffn_down_shexp.weight", {sh_inter, hidden},
                   util::GGUFTensorType::BFLOAT16) ||
            !check(p + "ffn_gate_inp_shexp.weight", {hidden, 1U}, util::GGUFTensorType::BFLOAT16) ||
            !check(p + "ffn_gate_exps.weight", {hidden, moe_inter, experts}, expert_weight_type) ||
            !check(p + "ffn_gate_exps.scale", gate_up_scale_shape, util::GGUFTensorType::FLOAT32) ||
            !check(p + "ffn_up_exps.weight", {hidden, moe_inter, experts}, expert_weight_type) ||
            !check(p + "ffn_up_exps.scale", gate_up_scale_shape, util::GGUFTensorType::FLOAT32) ||
            !check(p + "ffn_down_exps.weight", {moe_inter, hidden, experts}, expert_weight_type) ||
            !check(p + "ffn_down_exps.scale", down_scale_shape, util::GGUFTensorType::FLOAT32),
        false);
  }
  return true;
}

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime

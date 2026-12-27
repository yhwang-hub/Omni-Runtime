#include "Omni-Runtime/models/qwen4/executor.h"
#include "Omni-Runtime/models/qwen4/model.h"

#include <utility>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen4 {

backend::DeviceView Qwen4Executor::View(const std::string &name) const {
  const auto buffer = context_.buffers.find(name);
  if (buffer != context_.buffers.end()) {
    return buffer->second->view();
  }
  const auto weight = model_.weights().find(name);
  return weight == model_.weights().end() ? backend::DeviceView{} : weight->second.storage->view();
}

OperatorGraphBindings Qwen4Executor::Bindings() const {
  OperatorGraphBindings bindings =
      MakeOperatorGraphBindings([this](const std::string &name) { return View(name); });
  for (const auto &[name, weight] : model_.weights()) {
    bindings.values[name + ".type"] = static_cast<int32_t>(weight.type);
    bindings.values[name + ".scale"] = weight.scale;
  }
  return bindings;
}

bool Qwen4Executor::BindLayer(const int32_t layer, const bool is_verify,
                              OperatorGraphBindings *const bindings) const {
  OMNI_RETURN_VAL_IF(bindings == nullptr || layer < 0 ||
                         static_cast<size_t>(layer) >= state_.layers.size(),
                     false);
  const auto &c = model_.model_config();
  const bool is_recurrent = c.IsRecurrent(layer);
  const bool has_ple = c.HasPle(layer);
  bindings->values["is_recurrent"] = is_recurrent;
  bindings->values["is_full_attention"] = !is_recurrent;
  bindings->values["has_ple"] = has_ple;
  const DFlash2Model *const dflash2 = model_.dflash2_model();
  const int32_t tap_index = dflash2 != nullptr ? dflash2->FindTapIndex(layer) : -1;
  bindings->values["is_tap_layer"] = tap_index >= 0;
  bindings->values["tap_index"] = tap_index >= 0 ? tap_index : 0;
  bindings->values["tap_count"] =
      dflash2 != nullptr ? static_cast<int32_t>(dflash2->config().target_layer_ids.size()) : 1;
  const auto &state = state_.layers[layer];
  if (has_ple) {
    bindings->values["ple_conv_state"] = state.ple_conv_state->view();
    if (is_verify) {
      bindings->values["ple_gated_normed"] = state.verify_ple_conv_in->view();
    }
  }
  if (is_recurrent) {
    bindings->values["convolution_state"] = state.convolution->view();
    bindings->values["recurrent_state"] = state.recurrent->view();
    if (is_verify) {
      bindings->values["qkv"] = state.verify_qkv->view();
      bindings->values["alpha"] = state.verify_alpha->view();
      bindings->values["beta"] = state.verify_beta->view();
    }
  } else {
    bindings->values["key_cache"] = state.key->view();
    bindings->values["value_cache"] = state.value->view();
    bindings->values["qsa_pending_keys"] = state.qsa_pending_keys->view();
    bindings->values["qsa_pending_positions"] = state.qsa_pending_positions->view();
    bindings->values["qsa_compressed_k"] = state.qsa_compressed_k->view();
    if (is_verify) {
      bindings->values["qsa_qk"] = state.verify_qsa_qk->view();
    }
  }
  return true;
}

bool Qwen4Executor::MakeLanguageNodes(const int32_t tokens, const int32_t start,
                                      const bool is_decode, const bool is_verify,
                                      std::vector<backend::ComputeNode> *const embedding,
                                      std::vector<backend::ComputeNode> *const nodes) {
  OMNI_RETURN_VAL_IF(nodes == nullptr || (!is_decode && !is_verify && embedding == nullptr) ||
                         tokens <= 0 || tokens > kPrefillBatchTokens,
                     SetError("invalid qwen4 language graph output or batch size"));
  auto bindings = Bindings();
  const auto &c = model_.model_config();
  const int32_t hc_hidden = c.hc_hidden_size();
  const int32_t recurrent = c.recurrent_value_heads * c.recurrent_head_size;
  const int32_t channels = recurrent + 2 * c.recurrent_key_heads * c.recurrent_head_size;
  const int32_t qsa_qk_size =
      (c.qsa_indexer_n_heads + c.qsa_indexer_kv_heads) * c.qsa_indexer_head_dim;
  const bool use_cache_position = is_decode || is_verify || start < 0;
  const int32_t resolved_start = start < 0 ? 0 : start;
  const int32_t sample_rows = is_verify ? tokens : 1;
  const size_t scalar_bytes = backend::ElementBytes(ComputeType());
  const backend::DeviceView last_hc_hidden = View("hc_hidden").Slice(
      static_cast<size_t>(tokens - 1) * hc_hidden * scalar_bytes,
      static_cast<size_t>(hc_hidden) * scalar_bytes);
  const std::pair<std::string, OperatorGraphBindings::Value> values[] = {
      {"tokens", tokens},
      {"sample_rows", sample_rows},
      {"language_layers", c.layer_count},
      {"hidden_size", c.hidden_size},
      {"hc_count", c.hc_count},
      {"hc_hidden_size", hc_hidden},
      {"hc_lowrank", c.hc_lowrank},
      {"hc_inv_scale", 1.0F / static_cast<float>(c.hc_count)},
      {"hc_down_values", static_cast<uint64_t>(tokens) * c.hc_lowrank},
      {"sample_hc_down_values", static_cast<uint64_t>(sample_rows) * c.hc_lowrank},
      {"expert_count", c.expert_count},
      {"expert_used_count", c.expert_used_count},
      {"moe_inter", c.expert_feed_forward_size},
      {"shared_inter", c.shared_expert_feed_forward_size},
      {"shared_inter_values", static_cast<uint64_t>(tokens) * c.shared_expert_feed_forward_size},
      {"ple_embed_dim", c.ple_embed_dim},
      {"ple_ngram_size", c.ple_ngram_size},
      {"ple_heads_per_ngram", c.ple_heads_per_ngram},
      {"ple_head_dim", c.ple_head_dim()},
      {"ple_conv_kernel", c.ple_conv_kernel},
      {"ple_vocab_size", c.ple_vocab_size},
      {"eos_token_id", c.end_of_text_id},
      {"query_heads", c.query_head_count},
      {"kv_heads", c.key_value_head_count},
      {"head_size", c.head_size},
      {"query_size", c.query_head_count * c.head_size},
      {"query_gate_size", 2 * c.query_head_count * c.head_size},
      {"kv_size", c.key_value_head_count * c.head_size},
      {"query_rows", tokens * c.query_head_count},
      {"kv_rows", tokens * c.key_value_head_count},
      {"qsa_qk_size", qsa_qk_size},
      {"qsa_n_heads", c.qsa_indexer_n_heads},
      {"qsa_head_dim", c.qsa_indexer_head_dim},
      {"qsa_budget", c.qsa_indexer_budget},
      {"qsa_compress_ratio", c.qsa_indexer_compress_ratio},
      {"recurrent_size", recurrent},
      {"recurrent_channels", channels},
      {"recurrent_rows", tokens * c.recurrent_value_heads},
      {"recurrent_heads", c.recurrent_value_heads},
      {"recurrent_key_heads", c.recurrent_key_heads},
      {"recurrent_head_size", c.recurrent_head_size},
      {"conv_size", c.convolution_size},
      {"epsilon", c.rms_norm_epsilon},
      {"rope_base", c.rope_frequency_base},
      {"rotary_size", c.rotary_size},
      {"rope_t", c.mrope_sections[0]},
      {"rope_h", c.mrope_sections[1]},
      {"rope_w", c.mrope_sections[2]},
      {"capacity", model_.config().max_context_tokens()},
      {"start_position", resolved_start},
      {"cached_tokens",
       use_cache_position ? model_.config().max_context_tokens() : resolved_start + tokens},
      {"vocabulary", c.vocabulary_size},
      {"query_values", static_cast<uint64_t>(tokens) * c.query_head_count * c.head_size},
      {"recurrent_values", static_cast<uint64_t>(tokens) * recurrent},
      {"token_input", View(is_decode ? "sample" : "tokens")},
      {"attention_position", use_cache_position ? View("cache_position") : backend::DeviceView{}},
      {"sample_hc_hidden", is_verify ? View("hc_hidden") : last_hc_hidden},
  };
  for (const auto &[name, value] : values) {
    bindings.values[name] = value;
  }
  const OperatorIterationBinder bind_layer =
      [this, is_verify](const std::string &name, const int32_t layer,
                        OperatorGraphBindings *const iteration) {
        return name != "layer" || BindLayer(layer, is_verify, iteration);
      };
  nodes->clear();
  if (embedding != nullptr) {
    embedding->clear();
  }
  OMNI_RETURN_VAL_IF(
      !graph_config_.AppendSections({"embedding"}, bindings, bind_layer,
                                    (is_decode || is_verify) ? nodes : embedding) ||
          !graph_config_.AppendSections({"language", "sampling"}, bindings, bind_layer, nodes),
      false);
  if (is_decode) {
    OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"decode"}, bindings, bind_layer, nodes),
                       false);
  }
  return true;
}

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime

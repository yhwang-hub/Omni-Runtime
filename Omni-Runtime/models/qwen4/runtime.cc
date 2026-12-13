#include "Omni-Runtime/models/qwen4/executor.h"
#include "Omni-Runtime/models/qwen4/model.h"

#include <algorithm>
#include <vector>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen4 {

bool Qwen4Executor::Allocate(const std::string &name, const size_t bytes) {
  OMNI_RETURN_VAL_IF(context_.buffers.contains(name) || bytes == 0U,
                     SetError("invalid workspace allocation: " + name));
  memory::BufferPtr buffer;
  OMNI_RETURN_VAL_IF(
      !memory::AllocateDeviceBuffer(context_.backend, bytes, &context_.gpu_memory_bytes, &buffer),
      SetError("failed to allocate workspace: " + name));
  context_.buffers.emplace(name, std::move(buffer));
  return true;
}

bool Qwen4Executor::AllocateStorage() {
  const auto &c = model_.model_config();
  const auto &v = c.vision;
  const size_t batch = kPrefillBatchTokens;
  const size_t capacity = static_cast<size_t>(model_.config().max_context_tokens());
  const size_t hidden = static_cast<size_t>(c.hidden_size);
  const size_t hc_hidden = static_cast<size_t>(c.hc_hidden_size());
  const size_t query = static_cast<size_t>(c.query_head_count) * c.head_size;
  const size_t kv = static_cast<size_t>(c.key_value_head_count) * c.head_size;
  const size_t qsa_qk = static_cast<size_t>(c.qsa_indexer_n_heads + c.qsa_indexer_kv_heads) *
                        c.qsa_indexer_head_dim;
  const size_t qsa_q = static_cast<size_t>(c.qsa_indexer_n_heads) * c.qsa_indexer_head_dim;
  const size_t recurrent = static_cast<size_t>(c.recurrent_value_heads) * c.recurrent_head_size;
  const size_t channels =
      recurrent + 2U * static_cast<size_t>(c.recurrent_key_heads) * c.recurrent_head_size;
  const size_t vision_capacity =
      std::min<size_t>(capacity, static_cast<size_t>(kDefaultMaxVisionMergedTokens));
  const size_t patches = vision_capacity * v.merge_size * v.merge_size;
  const size_t vision_hidden = patches * v.hidden_size;
  const size_t scalar_bytes = backend::ElementBytes(ComputeType());

  const std::pair<std::string, size_t> fixed_workspaces[] = {
      {"tokens", batch * sizeof(int32_t)},
      {"positions", batch * 3U * sizeof(int32_t)},
      {"cache_position", sizeof(int32_t)},
      {"sample", static_cast<size_t>(kMaxVerifyTokens) * sizeof(int32_t)},
      {"ple_history", static_cast<size_t>(c.ple_ngram_size - 1) * sizeof(int32_t)},
      {"moe_expert_ids", batch * c.expert_used_count * sizeof(int32_t)},
      {"moe_expert_weights", batch * c.expert_used_count * sizeof(float)},
      {"moe_intermediate",
       batch * c.expert_used_count * c.expert_feed_forward_size * sizeof(float)},
      {"qsa_index_q", batch * qsa_q * sizeof(float)},
      {"decode_partials",
       std::max<size_t>(24U, static_cast<size_t>(kMaxVerifyTokens) * 8U) * c.query_head_count *
           (c.head_size + 2U) * sizeof(float)},
      {"vision_source", patches * v.patch_value_count()},
      {"vision_key", vision_hidden * sizeof(uint16_t)},
      {"vision_value", vision_hidden * sizeof(uint16_t)},
  };
  for (const auto &[name, bytes] : fixed_workspaces) {
    OMNI_RETURN_VAL_IF(!Allocate(name, bytes), false);
  }

  const std::pair<std::string, size_t> scalar_workspaces[] = {
      {"hidden", batch * hidden},
      {"hc_hidden", batch * hc_hidden},
      {"hc_normed", batch * hc_hidden},
      {"hc_down", batch * c.hc_lowrank},
      {"hc_up", batch * hc_hidden},
      {"hc_inject", batch * c.hc_count},
      {"block_input", batch * hidden},
      {"projected", batch * hidden},
      {"ple_embd", batch * c.ple_embed_dim},
      {"ple_key", batch * hc_hidden},
      {"ple_key_normed", batch * hc_hidden},
      {"ple_query_normed", batch * hc_hidden},
      {"ple_value", batch * hidden},
      {"ple_gated", batch * hc_hidden},
      {"ple_gated_normed", batch * hc_hidden},
      {"qg", batch * query * 2U},
      {"query", batch * query},
      {"query_normed", batch * query},
      {"attention_gate", batch * query},
      {"key", batch * kv},
      {"key_normed", batch * kv},
      {"value", batch * kv},
      {"qsa_qk", batch * qsa_qk},
      {"attention", batch * query},
      {"qkv", batch * channels},
      {"convolved", batch * channels},
      {"z", batch * recurrent},
      {"alpha", batch * c.recurrent_value_heads},
      {"beta", batch * c.recurrent_value_heads},
      {"delta", batch * recurrent},
      {"delta_normed", batch * recurrent},
      {"moe_logits", batch * c.expert_count},
      {"moe_routed", batch * hidden},
      {"sh_gate", batch * c.shared_expert_feed_forward_size},
      {"sh_up", batch * c.shared_expert_feed_forward_size},
      {"sh_out", batch * hidden},
      {"sh_gate_logit", batch},
      {"final_hidden", static_cast<size_t>(kMaxVerifyTokens) * hidden},
      {"logits", static_cast<size_t>(kMaxVerifyTokens) * c.vocabulary_size},
      {"vision_patches", patches * v.patch_value_count()},
      {"vision_patch_embedding", vision_hidden},
      {"vision_hidden", vision_hidden},
      {"vision_residual", vision_hidden},
      {"vision_normalized", vision_hidden},
      {"vision_qkv", vision_hidden * 3U},
      {"vision_query", vision_hidden},
      {"vision_attention", vision_hidden},
      {"vision_projected", vision_hidden},
      {"vision_feed_forward", patches * std::max(v.feed_forward_size, v.merged_hidden_size())},
      {"image_embedding", vision_capacity * hidden},
  };
  for (const auto &[name, count] : scalar_workspaces) {
    OMNI_RETURN_VAL_IF(!Allocate(name, count * scalar_bytes), false);
  }

  if (model_.dflash2_model() != nullptr) {
    const size_t tap_count = model_.dflash2_model()->config().target_layer_ids.size();
    const size_t tap_bytes = batch * tap_count * hidden * sizeof(uint16_t);
    OMNI_RETURN_VAL_IF(!Allocate("tapped_hidden", tap_bytes), false);
  }

  state_.layers.resize(c.layer_count);
  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    auto &state = state_.layers[layer];
    if (c.HasPle(layer)) {
      const size_t ple_state_len = static_cast<size_t>(c.ple_conv_kernel - 1) * c.ple_ngram_size;
      const size_t ple_state_bytes = hc_hidden * ple_state_len * sizeof(float);
      const size_t verify_ple_bytes = static_cast<size_t>(kMaxVerifyTokens) * hc_hidden * scalar_bytes;
      OMNI_RETURN_VAL_IF(
          !memory::AllocateDeviceBuffer(context_.backend, ple_state_bytes,
                                        &context_.gpu_memory_bytes, &state.ple_conv_state) ||
              !memory::AllocateDeviceBuffer(context_.backend, ple_state_bytes,
                                            &context_.gpu_memory_bytes,
                                            &state.backup_ple_conv_state) ||
              !memory::AllocateDeviceBuffer(context_.backend, verify_ple_bytes,
                                            &context_.gpu_memory_bytes, &state.verify_ple_conv_in),
          SetError("failed to allocate PLE dilated conv state"));
    }
    if (c.IsRecurrent(layer)) {
      const size_t conv_bytes = channels * (c.convolution_size - 1) * sizeof(float);
      const size_t recurrent_bytes = recurrent * c.recurrent_head_size * sizeof(float);
      const size_t verify_qkv_bytes = static_cast<size_t>(kMaxVerifyTokens) * channels * scalar_bytes;
      const size_t verify_gate_bytes =
          static_cast<size_t>(kMaxVerifyTokens) * c.recurrent_value_heads * scalar_bytes;
      OMNI_RETURN_VAL_IF(
          !memory::AllocateDeviceBuffer(context_.backend, conv_bytes, &context_.gpu_memory_bytes,
                                        &state.convolution) ||
              !memory::AllocateDeviceBuffer(context_.backend, recurrent_bytes,
                                            &context_.gpu_memory_bytes, &state.recurrent) ||
              !memory::AllocateDeviceBuffer(context_.backend, conv_bytes,
                                            &context_.gpu_memory_bytes,
                                            &state.backup_convolution) ||
              !memory::AllocateDeviceBuffer(context_.backend, recurrent_bytes,
                                            &context_.gpu_memory_bytes, &state.backup_recurrent) ||
              !memory::AllocateDeviceBuffer(context_.backend, verify_qkv_bytes,
                                            &context_.gpu_memory_bytes, &state.verify_qkv) ||
              !memory::AllocateDeviceBuffer(context_.backend, verify_gate_bytes,
                                            &context_.gpu_memory_bytes, &state.verify_alpha) ||
              !memory::AllocateDeviceBuffer(context_.backend, verify_gate_bytes,
                                            &context_.gpu_memory_bytes, &state.verify_beta),
          SetError("failed to allocate recurrent layer state"));
    } else {
      const size_t comp_blocks = capacity / static_cast<size_t>(c.qsa_indexer_compress_ratio);
      const size_t pending_keys_bytes = static_cast<size_t>(c.qsa_indexer_compress_ratio) *
                                        c.qsa_indexer_head_dim * sizeof(float);
      const size_t pending_pos_bytes =
          static_cast<size_t>(c.qsa_indexer_compress_ratio) * 3U * sizeof(int32_t);
      const size_t verify_qsa_qk_bytes =
          static_cast<size_t>(kMaxVerifyTokens) * qsa_qk * scalar_bytes;
      OMNI_RETURN_VAL_IF(
          !memory::AllocateDeviceBuffer(context_.backend, capacity * kv * sizeof(uint16_t),
                                        &context_.gpu_memory_bytes, &state.key) ||
              !memory::AllocateDeviceBuffer(context_.backend, capacity * kv * sizeof(uint16_t),
                                            &context_.gpu_memory_bytes, &state.value) ||
              !memory::AllocateDeviceBuffer(context_.backend, pending_keys_bytes,
                                            &context_.gpu_memory_bytes, &state.qsa_pending_keys) ||
              !memory::AllocateDeviceBuffer(context_.backend, pending_pos_bytes,
                                            &context_.gpu_memory_bytes,
                                            &state.qsa_pending_positions) ||
              !memory::AllocateDeviceBuffer(context_.backend, pending_keys_bytes,
                                            &context_.gpu_memory_bytes,
                                            &state.backup_qsa_pending_keys) ||
              !memory::AllocateDeviceBuffer(context_.backend, pending_pos_bytes,
                                            &context_.gpu_memory_bytes,
                                            &state.backup_qsa_pending_positions) ||
              !memory::AllocateDeviceBuffer(context_.backend, verify_qsa_qk_bytes,
                                            &context_.gpu_memory_bytes, &state.verify_qsa_qk) ||
              !memory::AllocateDeviceBuffer(
                  context_.backend, comp_blocks * c.qsa_indexer_head_dim * sizeof(float),
                  &context_.gpu_memory_bytes, &state.qsa_compressed_k),
          SetError("failed to allocate attention and QSA KV cache"));
    }
  }
  return true;
}

bool Qwen4Executor::ResetState() {
  for (auto &state : state_.layers) {
    if (state.recurrent != nullptr) {
      OMNI_RETURN_VAL_IF(!state.recurrent->Fill(0U) || !state.convolution->Fill(0U),
                         SetError("failed to reset recurrent state"));
    }
    if (state.ple_conv_state != nullptr) {
      OMNI_RETURN_VAL_IF(!state.ple_conv_state->Fill(0U), SetError("failed to reset PLE state"));
    }
    if (state.qsa_pending_keys != nullptr) {
      OMNI_RETURN_VAL_IF(!state.qsa_pending_keys->Fill(0U) ||
                             !state.qsa_pending_positions->Fill(0U) ||
                             !state.qsa_compressed_k->Fill(0U),
                         SetError("failed to reset QSA indexer state"));
    }
  }
  const auto &c = model_.model_config();
  state_.ple_history_host.assign(static_cast<size_t>(c.ple_ngram_size - 1), c.end_of_text_id);
  OMNI_RETURN_VAL_IF(!context_.buffers.at("ple_history")->CopyDataFromVector(state_.ple_history_host),
                     SetError("failed to initialize PLE n-gram history"));
  state_.used_token_count = 0;
  state_.next_rope_position = 0;
  state_.last_verify_count = 0;
  state_.pending_token_id = -1;
  state_.cached_tokens.clear();
  state_.pending_verify_tokens.clear();
  if (context_.dflash2 != nullptr) {
    OMNI_RETURN_VAL_IF(!context_.dflash2->Reset(), SetError(context_.dflash2->error_message()));
  }
  OMNI_RETURN_VAL_IF(!context_.buffers.at("cache_position")->Fill(0U),
                     SetError("failed to reset decode cache position"));
  return true;
}

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime

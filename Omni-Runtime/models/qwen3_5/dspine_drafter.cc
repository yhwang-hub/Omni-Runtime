#include "Omni-Runtime/models/qwen3_5/dspine_drafter.h"

#include <algorithm>
#include <utility>

#include "Omni-Runtime/gguf_serializer/gguf_serializer.h"
#include "Omni-Runtime/inference/model_loader/weight_loader.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen3_5 {

namespace {

bool ReadUInt32Meta(const util::GGUFSerializer &serializer, const std::string &key,
                    int32_t *const output) {
  OMNI_RETURN_VAL_IF(output == nullptr, false);
  const auto *const entry = serializer.FindMetadata(key);
  uint32_t raw = 0U;
  OMNI_RETURN_VAL_IF(entry == nullptr || !entry->value.Get(&raw), false);
  *output = static_cast<int32_t>(raw);
  return true;
}

bool ReadFloat32Meta(const util::GGUFSerializer &serializer, const std::string &key,
                     float *const output) {
  OMNI_RETURN_VAL_IF(output == nullptr, false);
  const auto *const entry = serializer.FindMetadata(key);
  OMNI_RETURN_VAL_IF(entry == nullptr || !entry->value.Get(output), false);
  return true;
}

bool ReadIntArrayMeta(const util::GGUFSerializer &serializer, const std::string &key,
                      std::vector<int32_t> *const output) {
  OMNI_RETURN_VAL_IF(output == nullptr, false);
  const auto *const entry = serializer.FindMetadata(key);
  OMNI_RETURN_VAL_IF(entry == nullptr || entry->value.type != util::GGUFValueType::ARRAY ||
                         entry->value.array.empty(),
                     false);
  output->clear();
  output->reserve(entry->value.array.size());
  for (const auto &item : entry->value.array) {
    int32_t v32 = 0;
    uint32_t u32 = 0U;
    int64_t v64 = 0;
    if (item.Get(&v32)) {
      output->push_back(v32);
    } else if (item.Get(&u32)) {
      output->push_back(static_cast<int32_t>(u32));
    } else if (item.Get(&v64)) {
      output->push_back(static_cast<int32_t>(v64));
    } else {
      return false;
    }
  }
  return true;
}

} // namespace

bool DSpineModel::SetError(const std::string &message) {
  error_message_ = message;
  return false;
}

int32_t DSpineModel::FindTapIndex(const int32_t target_layer) const {
  for (size_t idx = 0U; idx < config_.target_layer_ids.size(); ++idx) {
    if (config_.target_layer_ids[idx] == target_layer) {
      return static_cast<int32_t>(idx);
    }
  }
  return -1;
}

bool DSpineModel::Load(const std::string &gguf_path, const int32_t expected_hidden_size,
                       const int32_t expected_vocab_size, const int32_t expected_target_layers,
                       const WeightStorage &target_head_weight, const bool is_target_head_soa,
                       const std::shared_ptr<backend::Backend> &backend,
                       size_t *const gpu_memory_bytes) {
  OMNI_RETURN_VAL_IF(backend == nullptr || gpu_memory_bytes == nullptr,
                     SetError("invalid DSpineModel::Load arguments"));
  is_loaded_ = false;
  weights_.clear();
  tg_table_.reset();
  error_message_.clear();

  util::GGUFSerializer serializer;
  OMNI_RETURN_VAL_IF(!serializer.Parse(gguf_path), SetError(serializer.error_message()));
  OMNI_RETURN_VAL_IF(
      !ReadUInt32Meta(serializer, "dspine.block_count", &config_.layer_count) ||
          !ReadUInt32Meta(serializer, "dspine.embedding_length", &config_.hidden_size) ||
          !ReadUInt32Meta(serializer, "dspine.feed_forward_length", &config_.feed_forward_size) ||
          !ReadUInt32Meta(serializer, "dspine.attention.head_count", &config_.query_head_count) ||
          !ReadUInt32Meta(serializer, "dspine.attention.head_count_kv", &config_.kv_head_count) ||
          !ReadUInt32Meta(serializer, "dspine.attention.key_length", &config_.head_dim) ||
          !ReadUInt32Meta(serializer, "dspine.sliding_window", &config_.sliding_window) ||
          !ReadUInt32Meta(serializer, "dspine.vocab_size", &config_.vocabulary_size) ||
          !ReadUInt32Meta(serializer, "dspine.target_layer_count", &config_.target_layer_count) ||
          !ReadUInt32Meta(serializer, "dspine.block_size", &config_.block_size) ||
          !ReadUInt32Meta(serializer, "dspine.mask_token_id", &config_.mask_token_id) ||
          !ReadUInt32Meta(serializer, "dspine.bridge.code_size", &config_.code_size) ||
          !ReadUInt32Meta(serializer, "dspine.bridge.rank", &config_.rank) ||
          !ReadUInt32Meta(serializer, "dspine.refine.head_topk", &config_.head_topk) ||
          !ReadFloat32Meta(serializer, "dspine.rope.freq_base", &config_.rope_theta) ||
          !ReadFloat32Meta(serializer, "dspine.attention.layer_norm_rms_epsilon",
                           &config_.rms_norm_epsilon) ||
          !ReadFloat32Meta(serializer, "dspine.bridge.epsilon", &config_.bridge_epsilon) ||
          !ReadIntArrayMeta(serializer, "dspine.target_layer_ids", &config_.target_layer_ids),
      SetError("missing required DSpine GGUF metadata"));
  OMNI_RETURN_VAL_IF(config_.hidden_size != expected_hidden_size ||
                         config_.vocabulary_size != expected_vocab_size ||
                         config_.target_layer_count != expected_target_layers ||
                         config_.head_dim != 128 || config_.head_topk != 16,
                     SetError("DSpine checkpoint geometry does not match target model"));

  WeightLoader loader;
  for (const auto &tensor : serializer.model().tensors) {
    memory::BufferPtr buf;
    const auto type = static_cast<util::GGUFTensorType>(tensor.type_id);
    if (type == util::GGUFTensorType::Q8_0 && tensor.dimensions.size() == 2U &&
        tensor.dimensions[0] % 512U == 0U) {
      OMNI_RETURN_VAL_IF(!loader.LoadEncodedSoa(serializer, tensor.name, backend, &buf),
                         SetError(loader.error_message()));
    } else {
      OMNI_RETURN_VAL_IF(!loader.LoadEncoded(serializer, tensor.name, backend, &buf),
                         SetError(loader.error_message()));
    }
    *gpu_memory_bytes += buf->size_bytes();
    weights_.emplace(tensor.name, std::move(buf));
  }

  // Precompute TG[V, R] = (Head * output_norm) @ W_write[last] in BF16 once at load time.
  const size_t tg_bytes =
      static_cast<size_t>(config_.vocabulary_size) * config_.rank * sizeof(uint16_t);
  OMNI_RETURN_VAL_IF(
      !memory::AllocateDeviceBuffer(backend, tg_bytes, gpu_memory_bytes, &tg_table_),
      SetError("failed to allocate DSpine TG table"));
  const std::string last_write_name =
      "dspine.bridge.blk." + std::to_string(config_.layer_count - 1) + ".write.weight";
  OMNI_RETURN_VAL_IF(!weights_.contains("dspine.output_norm.weight") ||
                         !weights_.contains(last_write_name) ||
                         target_head_weight.storage == nullptr,
                     SetError("missing DSpine weights for TG precomputation"));
  const backend::DSpineBuildTg build_tg{
      .head_weight = target_head_weight.storage->view(),
      .norm_weight = weights_.at("dspine.output_norm.weight")->view(),
      .write_weight = weights_.at(last_write_name)->view(),
      .output = tg_table_->view(),
      .vocab_size = config_.vocabulary_size,
      .hidden_size = config_.hidden_size,
      .rank = config_.rank,
      .head_weight_type = static_cast<int32_t>(target_head_weight.type),
      .is_soa_head = is_target_head_soa,
  };
  OMNI_RETURN_VAL_IF(!backend->Compute(backend::ScalarType::kBFloat16, build_tg),
                     SetError("failed to precompute DSpine TG table"));
  is_loaded_ = true;
  return true;
}

DSpineDrafter::DSpineDrafter(const DSpineModel &model) : model_(model) {
}

bool DSpineDrafter::SetError(const std::string &message) {
  error_message_ = message;
  return false;
}

backend::DeviceView DSpineDrafter::WeightView(const std::string &name) const {
  const auto it = model_.weights().find(name);
  return it == model_.weights().end() ? backend::DeviceView{} : it->second->view();
}

backend::DeviceView DSpineDrafter::BufferView(const std::string &name) const {
  const auto it = buffers_.find(name);
  return it == buffers_.end() ? backend::DeviceView{} : it->second->view();
}

bool DSpineDrafter::Allocate(const std::string &name, const size_t bytes,
                             size_t *const gpu_memory_bytes) {
  OMNI_RETURN_VAL_IF(buffers_.contains(name) || bytes == 0U || gpu_memory_bytes == nullptr,
                     SetError("invalid DSpine workspace allocation: " + name));
  memory::BufferPtr buffer;
  OMNI_RETURN_VAL_IF(!memory::AllocateDeviceBuffer(backend_, bytes, gpu_memory_bytes, &buffer),
                     SetError("failed to allocate DSpine workspace: " + name));
  buffers_.emplace(name, std::move(buffer));
  return true;
}

bool DSpineDrafter::Init(const std::shared_ptr<backend::Backend> &backend,
                         const WeightStorage &target_embed_weight,
                         const WeightStorage &target_head_weight, const bool is_target_head_soa,
                         const int32_t block_size, size_t *const gpu_memory_bytes) {
  OMNI_RETURN_VAL_IF(backend == nullptr || gpu_memory_bytes == nullptr || !model_.IsLoaded() ||
                         block_size < 2 || block_size > model_.config().block_size,
                     SetError("invalid DSpineDrafter::Init arguments"));
  backend_ = backend;
  block_size_ = block_size;
  ring_position_host_ = 0;
  buffers_.clear();
  rings_.clear();
  draft_plan_.reset();
  append_tapped_view_ = backend::DeviceView{};
  for (auto &plan : append_plans_) {
    plan.reset();
  }

  const auto &c = model_.config();
  const size_t bf16 = sizeof(uint16_t);
  const size_t f32 = sizeof(float);
  const size_t b = static_cast<size_t>(block_size_);
  const size_t chunk = static_cast<size_t>(kContextChunkTokens);
  const size_t concat_dim = c.target_layer_ids.size() * static_cast<size_t>(c.hidden_size);
  const size_t q_dim = static_cast<size_t>(c.query_head_count) * c.head_dim;
  const size_t kv_dim = static_cast<size_t>(c.kv_head_count) * c.head_dim;
  const size_t draft_rows = b - 1U;
  const size_t num_chunks = (static_cast<size_t>(c.vocabulary_size) + 255U) / 256U;

  const std::pair<std::string, size_t> workspaces[] = {
      {"ring_position", sizeof(int32_t)},
      {"anchor_token", sizeof(int32_t)},
      {"block_ids", b * sizeof(int32_t)},
      {"draft_output", draft_rows * sizeof(int32_t)},
      // Context append buffers
      {"fc_q8", chunk * concat_dim},
      {"fc_scales", chunk * (concat_dim / 32U) * f32},
      {"ctx_hidden", chunk * c.hidden_size * bf16},
      {"ctx_q8", chunk * c.hidden_size},
      {"ctx_scales", chunk * (c.hidden_size / 32U) * f32},
      {"ctx_k", chunk * kv_dim * bf16},
      {"ctx_v", chunk * kv_dim * bf16},
      // Draft forward buffers
      {"residual", b * c.hidden_size * bf16},
      {"residual_mid", b * c.hidden_size * bf16},
      {"x_in", b * c.hidden_size * bf16},
      {"raw", b * c.hidden_size * bf16},
      {"q8_in", b * c.hidden_size},
      {"q8_scales", b * (c.hidden_size / 32U) * f32},
      {"q", b * q_dim * bf16},
      {"k", b * kv_dim * bf16},
      {"v", b * kv_dim * bf16},
      {"attn_out", b * q_dim * bf16},
      {"attn_q8", b * q_dim},
      {"attn_scales", b * (q_dim / 32U) * f32},
      {"projected", b * c.hidden_size * bf16},
      {"gate", b * c.feed_forward_size * bf16},
      {"up", b * c.feed_forward_size * bf16},
      {"ffn_q8", b * c.feed_forward_size},
      {"ffn_scales", b * (c.feed_forward_size / 32U) * f32},
      // Code bridge & refinement buffers
      {"bridge_normed", b * c.hidden_size * bf16},
      {"bridge_rms", b * f32},
      {"bridge_denom", b * f32},
      {"bridge_proj_in", b * c.code_size * bf16},
      {"bridge_code", b * c.code_size * bf16},
      {"bridge_packed", b * 3U * c.rank * bf16},
      {"bridge_msg", b * c.rank * bf16},
      {"bridge_delta", b * c.hidden_size * bf16},
      {"head_q8", draft_rows * c.hidden_size},
      {"head_scales", draft_rows * (c.hidden_size / 32U) * f32},
      {"draft_logits", draft_rows * c.vocabulary_size * bf16},
      {"chunk_max", draft_rows * num_chunks * f32},
      {"cand_ids", draft_rows * 16U * sizeof(int32_t)},
      {"cand_vals", draft_rows * 16U * f32},
  };
  for (const auto &[name, bytes] : workspaces) {
    OMNI_RETURN_VAL_IF(!Allocate(name, bytes, gpu_memory_bytes), false);
  }

  rings_.resize(static_cast<size_t>(c.layer_count));
  const size_t ring_bytes = static_cast<size_t>(c.sliding_window) * kv_dim * bf16;
  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    auto &ring = rings_[static_cast<size_t>(layer)];
    OMNI_RETURN_VAL_IF(!memory::AllocateDeviceBuffer(backend_, ring_bytes, gpu_memory_bytes,
                                                     &ring.key_cache) ||
                           !memory::AllocateDeviceBuffer(backend_, ring_bytes, gpu_memory_bytes,
                                                         &ring.value_cache),
                       SetError("failed to allocate DSpine context KV ring"));
  }
  OMNI_RETURN_VAL_IF(!Reset(), false);
  OMNI_RETURN_VAL_IF(
      !PrepareDraftPlan(target_embed_weight, target_head_weight, is_target_head_soa), false);
  return true;
}

bool DSpineDrafter::Reset() {
  ring_position_host_ = 0;
  OMNI_RETURN_VAL_IF(!buffers_.at("ring_position")->Fill(0U),
                     SetError("failed to reset DSpine ring position"));
  return true;
}

bool DSpineDrafter::SaveState(StateSnapshot *const snapshot) const {
  OMNI_RETURN_VAL_IF(snapshot == nullptr || backend_ == nullptr, false);
  snapshot->ring_position = ring_position_host_;
  const size_t layer_count = rings_.size();
  snapshot->key_caches.resize(layer_count);
  snapshot->value_caches.resize(layer_count);
  size_t ignored_bytes = 0U;
  for (size_t layer = 0U; layer < layer_count; ++layer) {
    const LayerRing &ring = rings_[layer];
    if (snapshot->key_caches[layer] == nullptr) {
      OMNI_RETURN_VAL_IF(
          !memory::AllocateDeviceBuffer(backend_, ring.key_cache->size_bytes(), &ignored_bytes,
                                        &snapshot->key_caches[layer]) ||
              !memory::AllocateDeviceBuffer(backend_, ring.value_cache->size_bytes(),
                                            &ignored_bytes, &snapshot->value_caches[layer]),
          false);
    }
    OMNI_RETURN_VAL_IF(!snapshot->key_caches[layer]->CopyFromBuffer(*ring.key_cache) ||
                           !snapshot->value_caches[layer]->CopyFromBuffer(*ring.value_cache),
                       false);
  }
  return true;
}

bool DSpineDrafter::RestoreState(const StateSnapshot &snapshot) {
  OMNI_RETURN_VAL_IF(snapshot.key_caches.size() != rings_.size() ||
                         snapshot.value_caches.size() != rings_.size(),
                     SetError("invalid DSpine state snapshot"));
  ring_position_host_ = snapshot.ring_position;
  OMNI_RETURN_VAL_IF(!buffers_.at("ring_position")
                          ->CopyFromHost(&ring_position_host_, sizeof(ring_position_host_)),
                     SetError("failed to restore DSpine ring position"));
  for (size_t layer = 0U; layer < rings_.size(); ++layer) {
    OMNI_RETURN_VAL_IF(snapshot.key_caches[layer] == nullptr ||
                           snapshot.value_caches[layer] == nullptr ||
                           !rings_[layer].key_cache->CopyFromBuffer(*snapshot.key_caches[layer]) ||
                           !rings_[layer].value_cache->CopyFromBuffer(*snapshot.value_caches[layer]),
                       SetError("failed to restore DSpine ring caches"));
  }
  return true;
}

bool DSpineDrafter::AdvanceRingPositionOnly(const int32_t token_count) {
  OMNI_RETURN_VAL_IF(token_count < 0, SetError("invalid DSpine AdvanceRingPositionOnly count"));
  if (token_count == 0) {
    return true;
  }
  ring_position_host_ += token_count;
  OMNI_RETURN_VAL_IF(!buffers_.at("ring_position")
                          ->CopyFromHost(&ring_position_host_, sizeof(ring_position_host_)),
                     SetError("failed to advance DSpine ring position"));
  return true;
}

bool DSpineDrafter::PrepareAppendPlan(const backend::DeviceView &tapped_hidden,
                                      const int32_t count) {
  OMNI_RETURN_VAL_IF(count <= 0 || count > kMaxAppendGraphTokens,
                     SetError("invalid DSpine append plan count"));
  if (append_tapped_view_.data != tapped_hidden.data ||
      append_tapped_view_.offset_bytes != tapped_hidden.offset_bytes) {
    for (auto &plan : append_plans_) {
      plan.reset();
    }
    append_tapped_view_ = tapped_hidden;
  }
  auto &plan = append_plans_[static_cast<size_t>(count)];
  if (plan != nullptr) {
    return true;
  }
  const auto &c = model_.config();
  const int32_t concat_dim = static_cast<int32_t>(c.target_layer_ids.size()) * c.hidden_size;
  const int32_t kv_dim = c.kv_head_count * c.head_dim;
  const size_t row_bytes = static_cast<size_t>(concat_dim) * sizeof(uint16_t);
  const backend::DeviceView slice =
      tapped_hidden.Slice(0U, static_cast<size_t>(count) * row_bytes);

  std::vector<backend::ComputeOperation> ops;
  ops.emplace_back(backend::QuantizeActivation{.input = slice,
                                               .weight_type = 8,
                                               .rows = count,
                                               .columns = concat_dim,
                                               .is_decode = true,
                                               .output = BufferView("fc_q8"),
                                               .scales = BufferView("fc_scales"),
                                               .is_ggml_rounding = false,
                                               .is_packed_nvfp4 = false,
                                               .is_packed_q8 = true});
  ops.emplace_back(backend::QuantizedLinear{.input = BufferView("fc_q8"),
                                            .weight = WeightView("dspine.fc.weight"),
                                            .weight_type = 8,
                                            .weight_scale = 1.0F,
                                            .rows = count,
                                            .inner = concat_dim,
                                            .columns = c.hidden_size,
                                            .output = BufferView("ctx_hidden"),
                                            .activation_scales = BufferView("fc_scales"),
                                            .activation_block_size = 32,
                                            .is_packed_nvfp4 = false,
                                            .is_ggml_split_k = false,
                                            .is_packed_q8 = true,
                                            .is_soa_weight = true});
  ops.emplace_back(backend::RmsNorm{.input = BufferView("ctx_hidden"),
                                    .weight = WeightView("dspine.hidden_norm.weight"),
                                    .rows = count,
                                    .hidden_size = c.hidden_size,
                                    .epsilon = c.rms_norm_epsilon,
                                    .output = BufferView("ctx_hidden"),
                                    .is_ggml_normalization = false,
                                    .is_float_weight = true});
  ops.emplace_back(backend::QuantizeActivation{.input = BufferView("ctx_hidden"),
                                               .weight_type = 8,
                                               .rows = count,
                                               .columns = c.hidden_size,
                                               .is_decode = true,
                                               .output = BufferView("ctx_q8"),
                                               .scales = BufferView("ctx_scales"),
                                               .is_ggml_rounding = false,
                                               .is_packed_nvfp4 = false,
                                               .is_packed_q8 = true});
  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    const std::string prefix = "dspine.blk." + std::to_string(layer) + ".";
    const auto &ring = rings_[static_cast<size_t>(layer)];
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("ctx_q8"),
                                              .weight = WeightView(prefix + "attn_k.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = count,
                                              .inner = c.hidden_size,
                                              .columns = kv_dim,
                                              .output = BufferView("ctx_k"),
                                              .activation_scales = BufferView("ctx_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("ctx_q8"),
                                              .weight = WeightView(prefix + "attn_v.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = count,
                                              .inner = c.hidden_size,
                                              .columns = kv_dim,
                                              .output = BufferView("ctx_v"),
                                              .activation_scales = BufferView("ctx_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::DSpineContextRopeCache{.key = BufferView("ctx_k"),
                                                     .value = BufferView("ctx_v"),
                                                     .key_weight =
                                                         WeightView(prefix + "attn_k_norm.weight"),
                                                     .ring_position = BufferView("ring_position"),
                                                     .key_cache = ring.key_cache->view(),
                                                     .value_cache = ring.value_cache->view(),
                                                     .token_count = count,
                                                     .kv_heads = c.kv_head_count,
                                                     .head_dim = c.head_dim,
                                                     .sliding_window = c.sliding_window,
                                                     .epsilon = c.rms_norm_epsilon,
                                                     .frequency_base = c.rope_theta});
  }
  backend::Allocation readback = buffers_.at("ring_position")->allocation();
  readback.size_bytes = sizeof(int32_t);
  OMNI_RETURN_VAL_IF(!backend_->CreateExecutionPlan(backend::ScalarType::kBFloat16, ops, readback,
                                                    &plan),
                     SetError("failed to capture DSpine resident append plan"));
  return true;
}

bool DSpineDrafter::AppendContext(const backend::DeviceView &tapped_hidden,
                                  const int32_t token_count) {
  OMNI_RETURN_VAL_IF(token_count < 0, SetError("invalid DSpine context token count"));
  if (token_count == 0) {
    return true;
  }
  if (token_count <= kMaxAppendGraphTokens && tapped_hidden.offset_bytes == 0U) {
    OMNI_RETURN_VAL_IF(!PrepareAppendPlan(tapped_hidden, token_count), false);
    double elapsed_ms = 0.0;
    int32_t dummy_pos = 0;
    OMNI_RETURN_VAL_IF(!append_plans_[static_cast<size_t>(token_count)]->Run(
                           sizeof(dummy_pos), &dummy_pos, &elapsed_ms),
                       SetError("DSpine resident append plan execution failed"));
    return AdvanceRingPositionOnly(token_count);
  }
  const auto &c = model_.config();
  const int32_t concat_dim = static_cast<int32_t>(c.target_layer_ids.size()) * c.hidden_size;
  const int32_t kv_dim = c.kv_head_count * c.head_dim;
  const size_t row_bytes = static_cast<size_t>(concat_dim) * sizeof(uint16_t);
  for (int32_t first = 0; first < token_count; first += kContextChunkTokens) {
    const int32_t count = std::min(kContextChunkTokens, token_count - first);
    const bool is_small = count <= 8;
    const backend::DeviceView slice =
        tapped_hidden.Slice(static_cast<size_t>(first) * row_bytes,
                            static_cast<size_t>(count) * row_bytes);
    OMNI_RETURN_VAL_IF(
        !backend_->Compute(backend::ScalarType::kBFloat16,
                           backend::QuantizeActivation{.input = slice,
                                                       .weight_type = 8,
                                                       .rows = count,
                                                       .columns = concat_dim,
                                                       .is_decode = is_small,
                                                       .output = BufferView("fc_q8"),
                                                       .scales = BufferView("fc_scales"),
                                                       .is_ggml_rounding = false,
                                                       .is_packed_nvfp4 = false,
                                                       .is_packed_q8 = true}) ||
            !backend_->Compute(backend::ScalarType::kBFloat16,
                               backend::QuantizedLinear{.input = BufferView("fc_q8"),
                                                        .weight = WeightView("dspine.fc.weight"),
                                                        .weight_type = 8,
                                                        .weight_scale = 1.0F,
                                                        .rows = count,
                                                        .inner = concat_dim,
                                                        .columns = c.hidden_size,
                                                        .output = BufferView("ctx_hidden"),
                                                        .activation_scales = BufferView("fc_scales"),
                                                        .activation_block_size = 32,
                                                        .is_packed_nvfp4 = false,
                                                        .is_ggml_split_k = false,
                                                        .is_packed_q8 = true,
                                                        .is_soa_weight = true}) ||
            !backend_->Compute(backend::ScalarType::kBFloat16,
                               backend::RmsNorm{.input = BufferView("ctx_hidden"),
                                                .weight = WeightView("dspine.hidden_norm.weight"),
                                                .rows = count,
                                                .hidden_size = c.hidden_size,
                                                .epsilon = c.rms_norm_epsilon,
                                                .output = BufferView("ctx_hidden"),
                                                .is_ggml_normalization = false,
                                                .is_float_weight = true}) ||
            !backend_->Compute(backend::ScalarType::kBFloat16,
                               backend::QuantizeActivation{.input = BufferView("ctx_hidden"),
                                                           .weight_type = 8,
                                                           .rows = count,
                                                           .columns = c.hidden_size,
                                                           .is_decode = is_small,
                                                           .output = BufferView("ctx_q8"),
                                                           .scales = BufferView("ctx_scales"),
                                                           .is_ggml_rounding = false,
                                                           .is_packed_nvfp4 = false,
                                                           .is_packed_q8 = true}),
        SetError("failed to project DSpine context features"));
    for (int32_t layer = 0; layer < c.layer_count; ++layer) {
      const std::string prefix = "dspine.blk." + std::to_string(layer) + ".";
      const auto &ring = rings_[static_cast<size_t>(layer)];
      OMNI_RETURN_VAL_IF(
          !backend_->Compute(backend::ScalarType::kBFloat16,
                             backend::QuantizedLinear{.input = BufferView("ctx_q8"),
                                                      .weight = WeightView(prefix + "attn_k.weight"),
                                                      .weight_type = 8,
                                                      .weight_scale = 1.0F,
                                                      .rows = count,
                                                      .inner = c.hidden_size,
                                                      .columns = kv_dim,
                                                      .output = BufferView("ctx_k"),
                                                      .activation_scales = BufferView("ctx_scales"),
                                                      .activation_block_size = 32,
                                                      .is_packed_nvfp4 = false,
                                                      .is_ggml_split_k = false,
                                                      .is_packed_q8 = true,
                                                      .is_soa_weight = true}) ||
              !backend_->Compute(
                  backend::ScalarType::kBFloat16,
                  backend::QuantizedLinear{.input = BufferView("ctx_q8"),
                                           .weight = WeightView(prefix + "attn_v.weight"),
                                           .weight_type = 8,
                                           .weight_scale = 1.0F,
                                           .rows = count,
                                           .inner = c.hidden_size,
                                           .columns = kv_dim,
                                           .output = BufferView("ctx_v"),
                                           .activation_scales = BufferView("ctx_scales"),
                                           .activation_block_size = 32,
                                           .is_packed_nvfp4 = false,
                                           .is_ggml_split_k = false,
                                           .is_packed_q8 = true,
                                           .is_soa_weight = true}) ||
              !backend_->Compute(
                  backend::ScalarType::kBFloat16,
                  backend::DSpineContextRopeCache{.key = BufferView("ctx_k"),
                                                  .value = BufferView("ctx_v"),
                                                  .key_weight =
                                                      WeightView(prefix + "attn_k_norm.weight"),
                                                  .ring_position = BufferView("ring_position"),
                                                  .key_cache = ring.key_cache->view(),
                                                  .value_cache = ring.value_cache->view(),
                                                  .token_count = count,
                                                  .kv_heads = c.kv_head_count,
                                                  .head_dim = c.head_dim,
                                                  .sliding_window = c.sliding_window,
                                                  .epsilon = c.rms_norm_epsilon,
                                                  .frequency_base = c.rope_theta}),
          SetError("failed to append DSpine layer context KV"));
    }
    ring_position_host_ += count;
    OMNI_RETURN_VAL_IF(
        !buffers_.at("ring_position")
             ->CopyFromHost(&ring_position_host_, sizeof(ring_position_host_)),
        SetError("failed to advance DSpine ring position"));
  }
  return true;
}

bool DSpineDrafter::PrepareDraftPlan(const WeightStorage &target_embed_weight,
                                     const WeightStorage &target_head_weight,
                                     const bool is_target_head_soa) {
  OMNI_RETURN_VAL_IF(target_embed_weight.storage == nullptr || target_head_weight.storage == nullptr,
                     SetError("missing target embed/head weights for DSpine draft plan"));
  const auto &c = model_.config();
  const int32_t b = block_size_;
  const int32_t q_dim = c.query_head_count * c.head_dim;
  const int32_t kv_dim = c.kv_head_count * c.head_dim;
  std::vector<backend::ComputeOperation> ops;

  ops.emplace_back(backend::DSpineFillBlockIds{.anchor_token = BufferView("anchor_token"),
                                               .output = BufferView("block_ids"),
                                               .block_size = b,
                                               .mask_token_id = c.mask_token_id});
  ops.emplace_back(backend::QuantizedEmbedding{
      .indices = BufferView("block_ids"),
      .weight = target_embed_weight.storage->view(),
      .weight_type = static_cast<int32_t>(target_embed_weight.type),
      .token_count = b,
      .hidden_size = c.hidden_size,
      .vocabulary_size = c.vocabulary_size,
      .output = BufferView("residual"),
  });
  ops.emplace_back(backend::RmsNorm{.input = BufferView("residual"),
                                    .weight = WeightView("dspine.blk.0.attn_norm.weight"),
                                    .rows = b,
                                    .hidden_size = c.hidden_size,
                                    .epsilon = c.rms_norm_epsilon,
                                    .output = BufferView("x_in"),
                                    .is_ggml_normalization = false,
                                    .is_float_weight = true});

  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    const std::string prefix = "dspine.blk." + std::to_string(layer) + ".";
    const std::string bridge_prefix = "dspine.bridge.blk." + std::to_string(layer) + ".";
    const auto &ring = rings_[static_cast<size_t>(layer)];
    ops.emplace_back(backend::QuantizeActivation{.input = BufferView("x_in"),
                                                 .weight_type = 8,
                                                 .rows = b,
                                                 .columns = c.hidden_size,
                                                 .is_decode = true,
                                                 .output = BufferView("q8_in"),
                                                 .scales = BufferView("q8_scales"),
                                                 .is_ggml_rounding = false,
                                                 .is_packed_nvfp4 = false,
                                                 .is_packed_q8 = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("q8_in"),
                                              .weight = WeightView(prefix + "attn_q.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = b,
                                              .inner = c.hidden_size,
                                              .columns = q_dim,
                                              .output = BufferView("q"),
                                              .activation_scales = BufferView("q8_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("q8_in"),
                                              .weight = WeightView(prefix + "attn_k.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = b,
                                              .inner = c.hidden_size,
                                              .columns = kv_dim,
                                              .output = BufferView("k"),
                                              .activation_scales = BufferView("q8_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("q8_in"),
                                              .weight = WeightView(prefix + "attn_v.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = b,
                                              .inner = c.hidden_size,
                                              .columns = kv_dim,
                                              .output = BufferView("v"),
                                              .activation_scales = BufferView("q8_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::DSpineDraftAttention{
        .query = BufferView("q"),
        .key = BufferView("k"),
        .value = BufferView("v"),
        .query_weight = WeightView(prefix + "attn_q_norm.weight"),
        .key_weight = WeightView(prefix + "attn_k_norm.weight"),
        .key_cache = ring.key_cache->view(),
        .value_cache = ring.value_cache->view(),
        .ring_position = BufferView("ring_position"),
        .output = BufferView("attn_out"),
        .block_size = b,
        .query_heads = c.query_head_count,
        .kv_heads = c.kv_head_count,
        .head_dim = c.head_dim,
        .sliding_window = c.sliding_window,
        .epsilon = c.rms_norm_epsilon,
        .frequency_base = c.rope_theta,
    });
    ops.emplace_back(backend::QuantizeActivation{.input = BufferView("attn_out"),
                                                 .weight_type = 8,
                                                 .rows = b,
                                                 .columns = q_dim,
                                                 .is_decode = true,
                                                 .output = BufferView("attn_q8"),
                                                 .scales = BufferView("attn_scales"),
                                                 .is_ggml_rounding = false,
                                                 .is_packed_nvfp4 = false,
                                                 .is_packed_q8 = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("attn_q8"),
                                              .weight = WeightView(prefix + "attn_output.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = b,
                                              .inner = q_dim,
                                              .columns = c.hidden_size,
                                              .output = BufferView("projected"),
                                              .activation_scales = BufferView("attn_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::ResidualRmsNorm{.input = BufferView("projected"),
                                              .residual = BufferView("residual"),
                                              .weight = WeightView(prefix + "ffn_norm.weight"),
                                              .rows = b,
                                              .hidden_size = c.hidden_size,
                                              .epsilon = c.rms_norm_epsilon,
                                              .residual_output = BufferView("residual_mid"),
                                              .output = BufferView("x_in"),
                                              .is_ggml_normalization = false,
                                              .is_float_weight = true});
    ops.emplace_back(backend::QuantizeActivation{.input = BufferView("x_in"),
                                                 .weight_type = 8,
                                                 .rows = b,
                                                 .columns = c.hidden_size,
                                                 .is_decode = true,
                                                 .output = BufferView("q8_in"),
                                                 .scales = BufferView("q8_scales"),
                                                 .is_ggml_rounding = false,
                                                 .is_packed_nvfp4 = false,
                                                 .is_packed_q8 = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("q8_in"),
                                              .weight = WeightView(prefix + "ffn_gate.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = b,
                                              .inner = c.hidden_size,
                                              .columns = c.feed_forward_size,
                                              .output = BufferView("gate"),
                                              .activation_scales = BufferView("q8_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("q8_in"),
                                              .weight = WeightView(prefix + "ffn_up.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = b,
                                              .inner = c.hidden_size,
                                              .columns = c.feed_forward_size,
                                              .output = BufferView("up"),
                                              .activation_scales = BufferView("q8_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::SwiGLU{.gate = BufferView("gate"),
                                     .up = BufferView("up"),
                                     .element_count = static_cast<uint64_t>(b) * c.feed_forward_size,
                                     .output = BufferView("gate"),
                                     .is_ggml_silu = false,
                                     .is_float_gate = false});
    ops.emplace_back(backend::QuantizeActivation{.input = BufferView("gate"),
                                                 .weight_type = 8,
                                                 .rows = b,
                                                 .columns = c.feed_forward_size,
                                                 .is_decode = true,
                                                 .output = BufferView("ffn_q8"),
                                                 .scales = BufferView("ffn_scales"),
                                                 .is_ggml_rounding = false,
                                                 .is_packed_nvfp4 = false,
                                                 .is_packed_q8 = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("ffn_q8"),
                                              .weight = WeightView(prefix + "ffn_down.weight"),
                                              .weight_type = 8,
                                              .weight_scale = 1.0F,
                                              .rows = b,
                                              .inner = c.feed_forward_size,
                                              .columns = c.hidden_size,
                                              .output = BufferView("projected"),
                                              .activation_scales = BufferView("ffn_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = true});
    ops.emplace_back(backend::Add{.lhs = BufferView("projected"),
                                  .rhs = BufferView("residual_mid"),
                                  .element_count = static_cast<uint64_t>(b) * c.hidden_size,
                                  .output = BufferView("raw")});

    // Adjacent Causal Injection (Code Bridge)
    ops.emplace_back(backend::DSpineBridgeNorm{.input = BufferView("raw"),
                                               .output = BufferView("bridge_normed"),
                                               .rms_output = BufferView("bridge_rms"),
                                               .rows = b,
                                               .width = c.hidden_size,
                                               .epsilon = c.bridge_epsilon,
                                               .is_code_scale = false});
    ops.emplace_back(backend::Linear{.input = BufferView("bridge_normed"),
                                     .weight = WeightView(bridge_prefix + "read.weight"),
                                     .rows = b,
                                     .inner = c.hidden_size,
                                     .columns = c.code_size,
                                     .output = BufferView("bridge_proj_in")});
    ops.emplace_back(backend::DSpineBridgeNorm{.input = BufferView("bridge_proj_in"),
                                               .output = BufferView("bridge_code"),
                                               .rms_output = backend::DeviceView{},
                                               .rows = b,
                                               .width = c.code_size,
                                               .epsilon = c.bridge_epsilon,
                                               .is_code_scale = true});
    ops.emplace_back(backend::Linear{.input = BufferView("bridge_code"),
                                     .weight = WeightView("dspine.bridge.proj.weight"),
                                     .rows = b,
                                     .inner = c.code_size,
                                     .columns = 3 * c.rank,
                                     .output = BufferView("bridge_packed")});
    ops.emplace_back(backend::DSpineBridgeGate{.packed = BufferView("bridge_packed"),
                                               .tsv = WeightView("dspine.bridge.tsv"),
                                               .anchor_token = BufferView("anchor_token"),
                                               .gate_bias = WeightView("dspine.bridge.gate_bias"),
                                               .output = BufferView("bridge_msg"),
                                               .block_size = b,
                                               .rank = c.rank,
                                               .vocab_size = c.vocabulary_size});
    ops.emplace_back(backend::Linear{.input = BufferView("bridge_msg"),
                                     .weight = WeightView(bridge_prefix + "write.weight"),
                                     .rows = b,
                                     .inner = c.rank,
                                     .columns = c.hidden_size,
                                     .output = BufferView("bridge_delta")});
    const bool is_last = layer == c.layer_count - 1;
    const std::string next_norm =
        is_last ? "dspine.output_norm.weight"
                : ("dspine.blk." + std::to_string(layer + 1) + ".attn_norm.weight");
    ops.emplace_back(backend::DSpineBridgeResidualNorm{
        .raw = BufferView("raw"),
        .rms = BufferView("bridge_rms"),
        .delta = BufferView("bridge_delta"),
        .norm_weight = WeightView(next_norm),
        .output = BufferView("x_in"),
        .residual_output = BufferView("residual"),
        .denom_output = is_last ? BufferView("bridge_denom") : backend::DeviceView{},
        .block_size = b,
        .hidden_size = c.hidden_size,
        .epsilon = c.rms_norm_epsilon,
    });
  }

  // Target LM head on mask rows 1..B-1
  const int32_t draft_rows = b - 1;
  const size_t row_bytes = static_cast<size_t>(c.hidden_size) * sizeof(uint16_t);
  const backend::DeviceView mask_hidden =
      BufferView("x_in").Slice(row_bytes, static_cast<size_t>(draft_rows) * row_bytes);
  if (target_head_weight.type == util::GGUFTensorType::Q8_0) {
    ops.emplace_back(backend::QuantizeActivation{.input = mask_hidden,
                                                 .weight_type = 8,
                                                 .rows = draft_rows,
                                                 .columns = c.hidden_size,
                                                 .is_decode = true,
                                                 .output = BufferView("head_q8"),
                                                 .scales = BufferView("head_scales"),
                                                 .is_ggml_rounding = false,
                                                 .is_packed_nvfp4 = false,
                                                 .is_packed_q8 = true});
    ops.emplace_back(backend::QuantizedLinear{.input = BufferView("head_q8"),
                                              .weight = target_head_weight.storage->view(),
                                              .weight_type = 8,
                                              .weight_scale = target_head_weight.scale,
                                              .rows = draft_rows,
                                              .inner = c.hidden_size,
                                              .columns = c.vocabulary_size,
                                              .output = BufferView("draft_logits"),
                                              .activation_scales = BufferView("head_scales"),
                                              .activation_block_size = 32,
                                              .is_packed_nvfp4 = false,
                                              .is_ggml_split_k = false,
                                              .is_packed_q8 = true,
                                              .is_soa_weight = is_target_head_soa});
  } else {
    ops.emplace_back(backend::Linear{.input = mask_hidden,
                                     .weight = target_head_weight.storage->view(),
                                     .rows = draft_rows,
                                     .inner = c.hidden_size,
                                     .columns = c.vocabulary_size,
                                     .output = BufferView("draft_logits")});
  }

  ops.emplace_back(backend::DSpineTopkRefine{
      .logits = BufferView("draft_logits"),
      .anchor_token = BufferView("anchor_token"),
      .rms = BufferView("bridge_rms"),
      .denom = BufferView("bridge_denom"),
      .packed = BufferView("bridge_packed"),
      .last_msg = BufferView("bridge_msg"),
      .tsv = WeightView("dspine.bridge.tsv"),
      .tg = model_.tg_table()->view(),
      .gate_bias = WeightView("dspine.bridge.gate_bias"),
      .chunk_max_scratch = BufferView("chunk_max"),
      .cand_ids_scratch = BufferView("cand_ids"),
      .cand_vals_scratch = BufferView("cand_vals"),
      .output = BufferView("draft_output"),
      .block_size = b,
      .vocab_size = c.vocabulary_size,
      .rank = c.rank,
  });

  const backend::Allocation readback = buffers_.at("draft_output")->allocation();
  OMNI_RETURN_VAL_IF(!backend_->CreateExecutionPlan(backend::ScalarType::kBFloat16, ops, readback,
                                                    &draft_plan_),
                     SetError("failed to capture DSpine draft execution graph"));
  return true;
}

bool DSpineDrafter::Propose(const int32_t anchor_token, const int32_t max_draft_tokens,
                            std::vector<int32_t> *const draft_tokens, double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(draft_tokens == nullptr || elapsed_ms == nullptr || draft_plan_ == nullptr,
                     SetError("invalid DSpineDrafter::Propose arguments"));
  draft_tokens->clear();
  *elapsed_ms = 0.0;
  const int32_t full_drafts = block_size_ - 1;
  if (max_draft_tokens <= 0 || full_drafts <= 0) {
    return true;
  }
  OMNI_RETURN_VAL_IF(
      !buffers_.at("anchor_token")->CopyFromHost(&anchor_token, sizeof(anchor_token)),
      SetError("failed to upload DSpine anchor token"));
  std::vector<int32_t> raw_drafts(static_cast<size_t>(full_drafts), 0);
  OMNI_RETURN_VAL_IF(!draft_plan_->Run(static_cast<size_t>(full_drafts) * sizeof(int32_t),
                                       raw_drafts.data(), elapsed_ms),
                     SetError("DSpine draft graph execution failed"));
  const int32_t count = std::min(max_draft_tokens, full_drafts);
  draft_tokens->assign(raw_drafts.begin(), raw_drafts.begin() + count);
  return true;
}

} // namespace qwen3_5
} // namespace inference
} // namespace omni_runtime

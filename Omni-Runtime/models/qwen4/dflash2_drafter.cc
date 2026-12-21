#include "Omni-Runtime/models/qwen4/dflash2_drafter.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "Omni-Runtime/gguf_serializer/gguf_serializer.h"
#include "Omni-Runtime/inference/model_loader/weight_loader.h"
#include "Omni-Runtime/models/qwen4/model.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen4 {

namespace {

bool IsQ8PackableDraftWeight(const std::string &name) {
  if (name == "dflash2.fc.weight") {
    return true;
  }
  static constexpr const char *kSuffixes[] = {
      ".attn_q.weight",   ".attn_output.weight", ".ffn_gate.weight",
      ".ffn_up.weight",   ".ffn_down.weight",
  };
  for (const char *const suffix : kSuffixes) {
    const size_t suffix_len = std::strlen(suffix);
    if (name.size() >= suffix_len &&
        name.compare(name.size() - suffix_len, suffix_len, suffix) == 0) {
      return true;
    }
  }
  return false;
}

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

bool DFlash2Model::SetError(const std::string &message) {
  error_message_ = message;
  return false;
}

std::string DFlash2Model::ScaleNameForWeight(const std::string &weight_name) {
  static constexpr const char *kSuffix = ".weight";
  const size_t suffix_len = std::strlen(kSuffix);
  if (weight_name.size() >= suffix_len &&
      weight_name.compare(weight_name.size() - suffix_len, suffix_len, kSuffix) == 0) {
    return weight_name.substr(0U, weight_name.size() - suffix_len) + ".weight_scale";
  }
  return weight_name + "_scale";
}

int32_t DFlash2Model::FindTapIndex(const int32_t target_layer) const {
  // Layer k's output is captured at the input (block_input) of layer k + 1.
  for (size_t idx = 0U; idx < config_.target_layer_ids.size(); ++idx) {
    if (config_.target_layer_ids[idx] + 1 == target_layer) {
      return static_cast<int32_t>(idx);
    }
  }
  return -1;
}

bool DFlash2Model::Load(const std::string &gguf_path, const int32_t expected_hidden_size,
                        const int32_t expected_vocab_size,
                        const std::shared_ptr<backend::Backend> &backend,
                        size_t *const gpu_memory_bytes) {
  OMNI_RETURN_VAL_IF(backend == nullptr || gpu_memory_bytes == nullptr,
                     SetError("invalid DFlash2Model::Load arguments"));
  is_loaded_ = false;
  weights_.clear();
  error_message_.clear();

  util::GGUFSerializer serializer;
  OMNI_RETURN_VAL_IF(!serializer.Parse(gguf_path), SetError(serializer.error_message()));
  OMNI_RETURN_VAL_IF(
      !ReadUInt32Meta(serializer, "dflash2.block_count", &config_.layer_count) ||
          !ReadUInt32Meta(serializer, "dflash2.embedding_length", &config_.hidden_size) ||
          !ReadUInt32Meta(serializer, "dflash2.feed_forward_length", &config_.feed_forward_size) ||
          !ReadUInt32Meta(serializer, "dflash2.attention.head_count", &config_.query_head_count) ||
          !ReadUInt32Meta(serializer, "dflash2.attention.head_count_kv", &config_.kv_head_count) ||
          !ReadUInt32Meta(serializer, "dflash2.attention.key_length", &config_.head_dim) ||
          !ReadUInt32Meta(serializer, "dflash2.sliding_window", &config_.sliding_window) ||
          !ReadUInt32Meta(serializer, "dflash2.vocab_size", &config_.vocabulary_size) ||
          !ReadUInt32Meta(serializer, "dflash2.block_size", &config_.block_size) ||
          !ReadUInt32Meta(serializer, "dflash2.mask_token_id", &config_.mask_token_id) ||
          !ReadUInt32Meta(serializer, "dflash2.conv.kernel_size", &config_.conv_kernel_size) ||
          !ReadUInt32Meta(serializer, "dflash2.conv.group_size", &config_.conv_group_size) ||
          !ReadUInt32Meta(serializer, "dflash2.selector.rank", &config_.selector_rank) ||
          !ReadUInt32Meta(serializer, "dflash2.selector.top_k", &config_.selector_top_k) ||
          !ReadFloat32Meta(serializer, "dflash2.rope.freq_base", &config_.rope_theta) ||
          !ReadFloat32Meta(serializer, "dflash2.attention.layer_norm_rms_epsilon",
                           &config_.rms_norm_epsilon) ||
          !ReadIntArrayMeta(serializer, "dflash2.target_layer_ids", &config_.target_layer_ids),
      SetError("missing required DFlash2 GGUF metadata"));
  OMNI_RETURN_VAL_IF(config_.hidden_size != expected_hidden_size ||
                         config_.vocabulary_size != expected_vocab_size ||
                         config_.head_dim != 128 || config_.selector_top_k != 16 ||
                         config_.hidden_size % config_.conv_group_size != 0,
                     SetError("DFlash2 checkpoint geometry does not match target Qwen4 model"));

  WeightLoader loader;
  weight_formats_.clear();
  std::vector<std::pair<std::string, uint64_t>> fp8_weights;
  std::unordered_map<std::string, std::pair<uint32_t, std::vector<uint64_t>>> tensor_meta;
  for (const auto &tensor : serializer.model().tensors) {
    tensor_meta.emplace(tensor.name, std::make_pair(tensor.type_id, tensor.dimensions));
    memory::BufferPtr buf;
    if (tensor.type_id == static_cast<uint32_t>(util::GGUFTensorType::FP8_E4M3) &&
        tensor.dimensions.size() == 2U) {
      OMNI_RETURN_VAL_IF(!loader.LoadEncoded(serializer, tensor.name, backend, &buf),
                         SetError(loader.error_message()));
      weight_formats_.emplace(tensor.name, WeightFormat::kFp8Channel);
      fp8_weights.emplace_back(tensor.name, tensor.dimensions[1]);
    } else if (IsQ8PackableDraftWeight(tensor.name) &&
               tensor.type_id == static_cast<uint32_t>(util::GGUFTensorType::BFLOAT16) &&
               tensor.dimensions.size() == 2U && tensor.dimensions[0] % 256U == 0U &&
               backend->kind() == backend::BackendKind::kCuda) {
      std::vector<uint8_t> raw_bf16;
      OMNI_RETURN_VAL_IF(
          !serializer.ReadTensorBytes(tensor.name, 0U, tensor.storage_size_bytes, &raw_bf16),
          SetError("cannot read DFlash2 weight for Q8_0 packing: " + tensor.name));
      std::vector<uint8_t> q8_bytes;
      OMNI_RETURN_VAL_IF(
          !PackBf16ToQ8_0(raw_bf16.data(), static_cast<size_t>(tensor.dimensions[0]),
                          static_cast<size_t>(tensor.dimensions[1]), &q8_bytes),
          SetError("cannot pack DFlash2 weight to Q8_0: " + tensor.name));
      buf = memory::Buffer::CreateDeviceBufferFromVector(backend, q8_bytes);
      OMNI_RETURN_VAL_IF(buf == nullptr,
                         SetError("cannot upload DFlash2 Q8_0 weight: " + tensor.name));
      weight_formats_.emplace(tensor.name, WeightFormat::kQ8_0);
    } else {
      OMNI_RETURN_VAL_IF(!loader.LoadEncoded(serializer, tensor.name, backend, &buf),
                         SetError(loader.error_message()));
      weight_formats_.emplace(tensor.name, WeightFormat::kBFloat16);
    }
    *gpu_memory_bytes += buf->size_bytes();
    weights_.emplace(tensor.name, std::move(buf));
  }
  for (const auto &[weight_name, columns] : fp8_weights) {
    const std::string scale_name = ScaleNameForWeight(weight_name);
    const auto it = tensor_meta.find(scale_name);
    OMNI_RETURN_VAL_IF(it == tensor_meta.end() ||
                           it->second.first !=
                               static_cast<uint32_t>(util::GGUFTensorType::FLOAT32) ||
                           it->second.second.size() != 1U || it->second.second[0] != columns,
                       SetError("missing or incompatible DFlash2 FP8 channel scale: " +
                                scale_name));
  }
  is_loaded_ = true;
  return true;
}

DFlash2Drafter::DFlash2Drafter(const DFlash2Model &model) : model_(model) {
}

bool DFlash2Drafter::SetError(const std::string &message) {
  error_message_ = message;
  return false;
}

backend::DeviceView DFlash2Drafter::WeightView(const std::string &name) const {
  const auto it = model_.weights().find(name);
  return it == model_.weights().end() ? backend::DeviceView{} : it->second->view();
}

backend::DeviceView DFlash2Drafter::BufferView(const std::string &name) const {
  const auto it = buffers_.find(name);
  return it == buffers_.end() ? backend::DeviceView{} : it->second->view();
}

bool DFlash2Drafter::Allocate(const std::string &name, const size_t bytes,
                              size_t *const gpu_memory_bytes) {
  OMNI_RETURN_VAL_IF(buffers_.contains(name) || bytes == 0U || gpu_memory_bytes == nullptr,
                     SetError("invalid DFlash2 workspace allocation: " + name));
  memory::BufferPtr buffer;
  OMNI_RETURN_VAL_IF(!memory::AllocateDeviceBuffer(backend_, bytes, gpu_memory_bytes, &buffer),
                     SetError("failed to allocate DFlash2 workspace: " + name));
  buffers_.emplace(name, std::move(buffer));
  return true;
}

bool DFlash2Drafter::Init(const std::shared_ptr<backend::Backend> &backend,
                          const WeightStorage &target_embed_weight,
                          const WeightStorage &target_head_weight, const int32_t block_size,
                          size_t *const gpu_memory_bytes) {
  OMNI_RETURN_VAL_IF(backend == nullptr || gpu_memory_bytes == nullptr || !model_.IsLoaded() ||
                         block_size < 2 || block_size > model_.config().block_size,
                     SetError("invalid DFlash2Drafter::Init arguments"));
  backend_ = backend;
  block_size_ = block_size;
  ring_position_host_ = 0;
  append_tapped_address_ = 0U;
  buffers_.clear();
  rings_.clear();
  draft_plan_.reset();
  for (auto &plan : append_plans_) {
    plan.reset();
  }

  const auto &c = model_.config();
  const size_t bf16 = sizeof(uint16_t);
  const size_t f32 = sizeof(float);
  const size_t b = static_cast<size_t>(block_size_);
  const size_t chunk = static_cast<size_t>(kContextChunkTokens);
  const size_t q_dim = static_cast<size_t>(c.query_head_count) * c.head_dim;
  const size_t kv_dim = static_cast<size_t>(c.kv_head_count) * c.head_dim;
  const size_t conv_coeff_dim =
      2U * static_cast<size_t>(c.conv_kernel_size) * (c.hidden_size / c.conv_group_size);
  const size_t draft_rows = b - 1U;
  const size_t num_chunks = (static_cast<size_t>(c.vocabulary_size) + 255U) / 256U;

  const std::pair<std::string, size_t> workspaces[] = {
      {"ring_position", sizeof(int32_t)},
      {"anchor_token", sizeof(int32_t)},
      {"block_ids", b * sizeof(int32_t)},
      {"draft_output", draft_rows * sizeof(int32_t)},
      {"ctx_hidden", chunk * c.hidden_size * bf16},
      {"ctx_k", chunk * kv_dim * bf16},
      {"ctx_v", chunk * kv_dim * bf16},
      {"residual", b * c.hidden_size * bf16},
      {"x_in", b * c.hidden_size * bf16},
      {"conv_coeff", b * conv_coeff_dim * bf16},
      {"conv_out", b * c.hidden_size * bf16},
      {"q", b * q_dim * bf16},
      {"k", b * kv_dim * bf16},
      {"v", b * kv_dim * bf16},
      {"attn_out", b * q_dim * bf16},
      {"projected", b * c.hidden_size * bf16},
      {"gate", b * c.feed_forward_size * bf16},
      {"up", b * c.feed_forward_size * bf16},
      {"h_proj", draft_rows * c.selector_rank * bf16},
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
                       SetError("failed to allocate DFlash2 context KV ring"));
  }
  OMNI_RETURN_VAL_IF(!Reset(), false);
  OMNI_RETURN_VAL_IF(!PrepareDraftPlan(target_embed_weight, target_head_weight), false);
  return true;
}

bool DFlash2Drafter::Reset() {
  ring_position_host_ = 0;
  OMNI_RETURN_VAL_IF(!buffers_.at("ring_position")->Fill(0U),
                     SetError("failed to reset DFlash2 ring position"));
  return true;
}

bool DFlash2Drafter::SaveState(StateSnapshot *const snapshot) const {
  OMNI_RETURN_VAL_IF(snapshot == nullptr || backend_ == nullptr, false);
  snapshot->ring_position = ring_position_host_;
  snapshot->key_caches.clear();
  snapshot->value_caches.clear();
  snapshot->key_caches.reserve(rings_.size());
  snapshot->value_caches.reserve(rings_.size());
  size_t ignored_bytes = 0U;
  for (const LayerRing &ring : rings_) {
    memory::BufferPtr key_copy;
    memory::BufferPtr value_copy;
    OMNI_RETURN_VAL_IF(
        !memory::AllocateDeviceBuffer(backend_, ring.key_cache->size_bytes(), &ignored_bytes,
                                      &key_copy) ||
            !memory::AllocateDeviceBuffer(backend_, ring.value_cache->size_bytes(), &ignored_bytes,
                                          &value_copy) ||
            !key_copy->CopyFromBuffer(*ring.key_cache) ||
            !value_copy->CopyFromBuffer(*ring.value_cache),
        false);
    snapshot->key_caches.push_back(std::move(key_copy));
    snapshot->value_caches.push_back(std::move(value_copy));
  }
  return true;
}

bool DFlash2Drafter::RestoreState(const StateSnapshot &snapshot) {
  OMNI_RETURN_VAL_IF(snapshot.key_caches.size() != rings_.size() ||
                         snapshot.value_caches.size() != rings_.size(),
                     SetError("invalid DFlash2 snapshot layer count"));
  for (size_t i = 0U; i < rings_.size(); ++i) {
    OMNI_RETURN_VAL_IF(!rings_[i].key_cache->CopyFromBuffer(*snapshot.key_caches[i]) ||
                           !rings_[i].value_cache->CopyFromBuffer(*snapshot.value_caches[i]),
                       SetError("failed to restore DFlash2 ring KV cache"));
  }
  ring_position_host_ = snapshot.ring_position;
  OMNI_RETURN_VAL_IF(
      !buffers_.at("ring_position")->CopyFromHost(&ring_position_host_, sizeof(ring_position_host_)),
      SetError("failed to restore DFlash2 ring position"));
  return true;
}

backend::ComputeOperation DFlash2Drafter::MakeLinearOp(
    const std::string &weight_name, const backend::DeviceView &input, const int32_t rows,
    const int32_t inner, const int32_t columns, const backend::DeviceView &output) const {
  const DFlash2Model::WeightFormat format = model_.GetWeightFormat(weight_name);
  if (format == DFlash2Model::WeightFormat::kFp8Channel) {
    return backend::Fp8ChannelLinear{
        .input = input,
        .weight = WeightView(weight_name),
        .weight_scales = WeightView(DFlash2Model::ScaleNameForWeight(weight_name)),
        .rows = rows,
        .inner = inner,
        .columns = columns,
        .output = output};
  }
  if (format == DFlash2Model::WeightFormat::kQ8_0) {
    return backend::QuantizedLinear{
        .input = input,
        .weight = WeightView(weight_name),
        .weight_type = static_cast<int32_t>(util::GGUFTensorType::Q8_0),
        .weight_scale = 1.0F,
        .rows = rows,
        .inner = inner,
        .columns = columns,
        .output = output};
  }
  return backend::Linear{.input = input,
                         .weight = WeightView(weight_name),
                         .rows = rows,
                         .inner = inner,
                         .columns = columns,
                         .output = output};
}

bool DFlash2Drafter::PrepareAppendPlan(const backend::DeviceView &tapped_hidden,
                                       const int32_t count) {
  OMNI_RETURN_VAL_IF(count <= 0 || count > kMaxAppendGraphTokens,
                     SetError("invalid DFlash2 append plan token count"));
  const uint64_t addr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tapped_hidden.data)) +
      static_cast<uint64_t>(tapped_hidden.offset_bytes);
  if (append_tapped_address_ != addr) {
    for (auto &plan : append_plans_) {
      plan.reset();
    }
    append_tapped_address_ = addr;
  }
  if (append_plans_[static_cast<size_t>(count)] != nullptr) {
    return true;
  }
  const auto &c = model_.config();
  const int32_t concat_dim = static_cast<int32_t>(c.target_layer_ids.size()) * c.hidden_size;
  const int32_t kv_dim = c.kv_head_count * c.head_dim;
  const size_t bf16 = sizeof(uint16_t);
  const backend::DeviceView chunk_tap =
      tapped_hidden.Slice(0U, static_cast<size_t>(count) * concat_dim * bf16);
  const backend::DeviceView ctx_hidden =
      BufferView("ctx_hidden").Slice(0U, static_cast<size_t>(count) * c.hidden_size * bf16);
  const backend::DeviceView ctx_k =
      BufferView("ctx_k").Slice(0U, static_cast<size_t>(count) * kv_dim * bf16);
  const backend::DeviceView ctx_v =
      BufferView("ctx_v").Slice(0U, static_cast<size_t>(count) * kv_dim * bf16);

  std::vector<backend::ComputeNode> nodes;
  const auto push = [&nodes](backend::ComputeOperation op) {
    backend::ComputeNode node;
    node.operation = std::move(op);
    if (!nodes.empty()) {
      node.dependencies.push_back(static_cast<uint32_t>(nodes.size() - 1U));
    }
    nodes.push_back(std::move(node));
  };
  push(MakeLinearOp("dflash2.fc.weight", chunk_tap, count, concat_dim, c.hidden_size, ctx_hidden));
  push(backend::RmsNorm{.input = ctx_hidden,
                        .weight = WeightView("dflash2.hidden_norm.weight"),
                        .rows = count,
                        .hidden_size = c.hidden_size,
                        .epsilon = c.rms_norm_epsilon,
                        .output = ctx_hidden,
                        .is_ggml_normalization = false,
                        .is_float_weight = true});
  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    const std::string p = "dflash2.blk." + std::to_string(layer) + ".";
    push(MakeLinearOp(p + "attn_k.weight", ctx_hidden, count, c.hidden_size, kv_dim, ctx_k));
    push(MakeLinearOp(p + "attn_v.weight", ctx_hidden, count, c.hidden_size, kv_dim, ctx_v));
    push(backend::DSpineContextRopeCache{
        .key = ctx_k,
        .value = ctx_v,
        .key_weight = WeightView(p + "attn_k_norm.weight"),
        .ring_position = BufferView("ring_position"),
        .key_cache = rings_[static_cast<size_t>(layer)].key_cache->view(),
        .value_cache = rings_[static_cast<size_t>(layer)].value_cache->view(),
        .token_count = count,
        .kv_heads = c.kv_head_count,
        .head_dim = c.head_dim,
        .sliding_window = c.sliding_window,
        .epsilon = c.rms_norm_epsilon,
        .frequency_base = c.rope_theta});
  }
  backend::Allocation readback = buffers_.at("ring_position")->allocation();
  readback.size_bytes = sizeof(int32_t);
  OMNI_RETURN_VAL_IF(
      !backend_->CreateExecutionPlan(backend::ScalarType::kBFloat16, nodes, readback,
                                     &append_plans_[static_cast<size_t>(count)]),
      SetError("failed to capture DFlash2 resident append plan"));
  return true;
}

bool DFlash2Drafter::AdvanceRingPositionOnly(const int32_t token_count) {
  OMNI_RETURN_VAL_IF(token_count < 0, SetError("invalid DFlash2 AdvanceRingPositionOnly count"));
  if (token_count == 0) {
    return true;
  }
  ring_position_host_ += token_count;
  OMNI_RETURN_VAL_IF(!buffers_.at("ring_position")
                          ->CopyFromHost(&ring_position_host_, sizeof(ring_position_host_)),
                     SetError("failed to advance DFlash2 ring position"));
  return true;
}

bool DFlash2Drafter::AppendContext(const backend::DeviceView &tapped_hidden,
                                   const int32_t token_count) {
  OMNI_RETURN_VAL_IF(!tapped_hidden.IsValid() || token_count <= 0,
                     SetError("invalid DFlash2 AppendContext arguments"));
  if (token_count <= kMaxAppendGraphTokens) {
    OMNI_RETURN_VAL_IF(!PrepareAppendPlan(tapped_hidden, token_count), false);
    double elapsed_ms = 0.0;
    int32_t dummy_pos = 0;
    OMNI_RETURN_VAL_IF(!append_plans_[static_cast<size_t>(token_count)]->Run(
                           sizeof(dummy_pos), &dummy_pos, &elapsed_ms),
                       SetError("DFlash2 resident append plan execution failed"));
    ring_position_host_ += token_count;
    OMNI_RETURN_VAL_IF(!buffers_.at("ring_position")
                            ->CopyFromHost(&ring_position_host_, sizeof(ring_position_host_)),
                       SetError("failed to advance DFlash2 ring position"));
    return true;
  }
  const auto &c = model_.config();
  const int32_t concat_dim =
      static_cast<int32_t>(c.target_layer_ids.size()) * c.hidden_size;
  const int32_t kv_dim = c.kv_head_count * c.head_dim;
  const size_t bf16 = sizeof(uint16_t);
  const backend::ScalarType kType = backend::ScalarType::kBFloat16;

  for (int32_t offset = 0; offset < token_count; offset += kContextChunkTokens) {
    const int32_t count = std::min(kContextChunkTokens, token_count - offset);
    const backend::DeviceView chunk_tap = tapped_hidden.Slice(
        static_cast<size_t>(offset) * concat_dim * bf16,
        static_cast<size_t>(count) * concat_dim * bf16);
    const backend::DeviceView ctx_hidden =
        BufferView("ctx_hidden").Slice(0U, static_cast<size_t>(count) * c.hidden_size * bf16);
    const backend::DeviceView ctx_k =
        BufferView("ctx_k").Slice(0U, static_cast<size_t>(count) * kv_dim * bf16);
    const backend::DeviceView ctx_v =
        BufferView("ctx_v").Slice(0U, static_cast<size_t>(count) * kv_dim * bf16);

    OMNI_RETURN_VAL_IF(
        !backend_->Compute(
            kType, MakeLinearOp("dflash2.fc.weight", chunk_tap, count, concat_dim, c.hidden_size,
                                ctx_hidden)) ||
            !backend_->Compute(kType,
                               backend::RmsNorm{.input = ctx_hidden,
                                                .weight = WeightView("dflash2.hidden_norm.weight"),
                                                .rows = count,
                                                .hidden_size = c.hidden_size,
                                                .epsilon = c.rms_norm_epsilon,
                                                .output = ctx_hidden,
                                                .is_ggml_normalization = false,
                                                .is_float_weight = true}),
        SetError("DFlash2 context projection failed"));

    for (int32_t layer = 0; layer < c.layer_count; ++layer) {
      const std::string p = "dflash2.blk." + std::to_string(layer) + ".";
      OMNI_RETURN_VAL_IF(
          !backend_->Compute(kType, MakeLinearOp(p + "attn_k.weight", ctx_hidden, count,
                                                 c.hidden_size, kv_dim, ctx_k)) ||
              !backend_->Compute(kType, MakeLinearOp(p + "attn_v.weight", ctx_hidden, count,
                                                     c.hidden_size, kv_dim, ctx_v)) ||
              !backend_->Compute(
                  kType,
                  backend::DSpineContextRopeCache{
                      .key = ctx_k,
                      .value = ctx_v,
                      .key_weight = WeightView(p + "attn_k_norm.weight"),
                      .ring_position = BufferView("ring_position"),
                      .key_cache = rings_[static_cast<size_t>(layer)].key_cache->view(),
                      .value_cache = rings_[static_cast<size_t>(layer)].value_cache->view(),
                      .token_count = count,
                      .kv_heads = c.kv_head_count,
                      .head_dim = c.head_dim,
                      .sliding_window = c.sliding_window,
                      .epsilon = c.rms_norm_epsilon,
                      .frequency_base = c.rope_theta}),
          SetError("DFlash2 context KV cache update failed"));
    }

    ring_position_host_ += count;
    OMNI_RETURN_VAL_IF(!buffers_.at("ring_position")
                            ->CopyFromHost(&ring_position_host_, sizeof(ring_position_host_)),
                       SetError("failed to advance DFlash2 ring position"));
  }
  return true;
}

bool DFlash2Drafter::PrepareDraftPlan(const WeightStorage &target_embed_weight,
                                      const WeightStorage &target_head_weight) {
  OMNI_RETURN_VAL_IF(target_embed_weight.storage == nullptr ||
                         target_head_weight.storage == nullptr,
                     SetError("target embedding or head weight is null"));
  const auto &c = model_.config();
  const int32_t b = block_size_;
  const int32_t draft_rows = b - 1;
  const int32_t q_dim = c.query_head_count * c.head_dim;
  const int32_t kv_dim = c.kv_head_count * c.head_dim;
  const int32_t conv_coeff_dim = 2 * c.conv_kernel_size * (c.hidden_size / c.conv_group_size);
  const size_t bf16 = sizeof(uint16_t);

  std::vector<backend::ComputeNode> nodes;
  const auto push = [&nodes](backend::ComputeOperation op) {
    backend::ComputeNode node;
    node.operation = std::move(op);
    if (!nodes.empty()) {
      node.dependencies.push_back(static_cast<uint32_t>(nodes.size() - 1U));
    }
    nodes.push_back(std::move(node));
  };

  push(backend::DSpineFillBlockIds{.anchor_token = BufferView("anchor_token"),
                                   .output = BufferView("block_ids"),
                                   .block_size = b,
                                   .mask_token_id = c.mask_token_id});
  push(backend::QuantizedEmbedding{.indices = BufferView("block_ids"),
                                   .weight = target_embed_weight.storage->view(),
                                   .weight_type = static_cast<int32_t>(target_embed_weight.type),
                                   .token_count = b,
                                   .hidden_size = c.hidden_size,
                                   .vocabulary_size = c.vocabulary_size,
                                   .output = BufferView("residual")});

  for (int32_t layer = 0; layer < c.layer_count; ++layer) {
    const std::string p = "dflash2.blk." + std::to_string(layer) + ".";
    push(backend::RmsNorm{.input = BufferView("residual"),
                          .weight = WeightView(p + "attn_norm.weight"),
                          .rows = b,
                          .hidden_size = c.hidden_size,
                          .epsilon = c.rms_norm_epsilon,
                          .output = BufferView("x_in"),
                          .is_ggml_normalization = false,
                          .is_float_weight = true});
    push(backend::Linear{.input = BufferView("x_in"),
                         .weight = WeightView(p + "attn_conv.proj.weight"),
                         .rows = b,
                         .inner = c.hidden_size,
                         .columns = conv_coeff_dim,
                         .output = BufferView("conv_coeff")});
    push(backend::DFlashGroupedConv{.input = BufferView("x_in"),
                                    .coeff = BufferView("conv_coeff"),
                                    .base_kernel = WeightView(p + "attn_conv.base"),
                                    .block_size = b,
                                    .hidden_size = c.hidden_size,
                                    .group_size = c.conv_group_size,
                                    .taps = c.conv_kernel_size,
                                    .side = 0,
                                    .output = BufferView("conv_out")});
    push(MakeLinearOp(p + "attn_q.weight", BufferView("conv_out"), b, c.hidden_size, q_dim,
                      BufferView("q")));
    push(MakeLinearOp(p + "attn_k.weight", BufferView("conv_out"), b, c.hidden_size, kv_dim,
                      BufferView("k")));
    push(MakeLinearOp(p + "attn_v.weight", BufferView("conv_out"), b, c.hidden_size, kv_dim,
                      BufferView("v")));
    push(backend::DSpineDraftAttention{
        .query = BufferView("q"),
        .key = BufferView("k"),
        .value = BufferView("v"),
        .query_weight = WeightView(p + "attn_q_norm.weight"),
        .key_weight = WeightView(p + "attn_k_norm.weight"),
        .key_cache = rings_[static_cast<size_t>(layer)].key_cache->view(),
        .value_cache = rings_[static_cast<size_t>(layer)].value_cache->view(),
        .ring_position = BufferView("ring_position"),
        .output = BufferView("attn_out"),
        .block_size = b,
        .query_heads = c.query_head_count,
        .kv_heads = c.kv_head_count,
        .head_dim = c.head_dim,
        .sliding_window = c.sliding_window,
        .epsilon = c.rms_norm_epsilon,
        .frequency_base = c.rope_theta});
    push(MakeLinearOp(p + "attn_output.weight", BufferView("attn_out"), b, q_dim, c.hidden_size,
                      BufferView("projected")));
    push(backend::DFlashGroupedConv{.input = BufferView("projected"),
                                    .coeff = BufferView("conv_coeff"),
                                    .base_kernel = WeightView(p + "attn_conv.base"),
                                    .block_size = b,
                                    .hidden_size = c.hidden_size,
                                    .group_size = c.conv_group_size,
                                    .taps = c.conv_kernel_size,
                                    .side = 1,
                                    .output = BufferView("conv_out")});
    push(backend::ResidualRmsNorm{.input = BufferView("conv_out"),
                                  .residual = BufferView("residual"),
                                  .weight = WeightView(p + "ffn_norm.weight"),
                                  .rows = b,
                                  .hidden_size = c.hidden_size,
                                  .epsilon = c.rms_norm_epsilon,
                                  .residual_output = BufferView("residual"),
                                  .output = BufferView("x_in"),
                                  .is_ggml_normalization = false,
                                  .is_float_weight = true});
    push(backend::Linear{.input = BufferView("x_in"),
                         .weight = WeightView(p + "mlp_conv.proj.weight"),
                         .rows = b,
                         .inner = c.hidden_size,
                         .columns = conv_coeff_dim,
                         .output = BufferView("conv_coeff")});
    push(backend::DFlashGroupedConv{.input = BufferView("x_in"),
                                    .coeff = BufferView("conv_coeff"),
                                    .base_kernel = WeightView(p + "mlp_conv.base"),
                                    .block_size = b,
                                    .hidden_size = c.hidden_size,
                                    .group_size = c.conv_group_size,
                                    .taps = c.conv_kernel_size,
                                    .side = 0,
                                    .output = BufferView("conv_out")});
    push(MakeLinearOp(p + "ffn_gate.weight", BufferView("conv_out"), b, c.hidden_size,
                      c.feed_forward_size, BufferView("gate")));
    push(MakeLinearOp(p + "ffn_up.weight", BufferView("conv_out"), b, c.hidden_size,
                      c.feed_forward_size, BufferView("up")));
    push(backend::SwiGLU{.gate = BufferView("gate"),
                         .up = BufferView("up"),
                         .element_count = static_cast<uint64_t>(b) * c.feed_forward_size,
                         .output = BufferView("gate")});
    push(MakeLinearOp(p + "ffn_down.weight", BufferView("gate"), b, c.feed_forward_size,
                      c.hidden_size, BufferView("projected")));
    push(backend::DFlashGroupedConv{.input = BufferView("projected"),
                                    .coeff = BufferView("conv_coeff"),
                                    .base_kernel = WeightView(p + "mlp_conv.base"),
                                    .block_size = b,
                                    .hidden_size = c.hidden_size,
                                    .group_size = c.conv_group_size,
                                    .taps = c.conv_kernel_size,
                                    .side = 1,
                                    .output = BufferView("conv_out")});
    push(backend::Add{.lhs = BufferView("residual"),
                      .rhs = BufferView("conv_out"),
                      .element_count = static_cast<uint64_t>(b) * c.hidden_size,
                      .output = BufferView("residual")});
  }

  push(backend::RmsNorm{.input = BufferView("residual"),
                        .weight = WeightView("dflash2.output_norm.weight"),
                        .rows = b,
                        .hidden_size = c.hidden_size,
                        .epsilon = c.rms_norm_epsilon,
                        .output = BufferView("x_in"),
                        .is_ggml_normalization = false,
                        .is_float_weight = true});

  const backend::DeviceView draft_h = BufferView("x_in").Slice(
      static_cast<size_t>(c.hidden_size) * bf16,
      static_cast<size_t>(draft_rows) * c.hidden_size * bf16);
  push(backend::QuantizedLinear{.input = draft_h,
                                .weight = target_head_weight.storage->view(),
                                .weight_type = static_cast<int32_t>(target_head_weight.type),
                                .weight_scale = target_head_weight.scale,
                                .rows = draft_rows,
                                .inner = c.hidden_size,
                                .columns = c.vocabulary_size,
                                .output = BufferView("draft_logits")});
  push(backend::Linear{.input = draft_h,
                       .weight = WeightView("dflash2.selector.hidden_proj.weight"),
                       .rows = draft_rows,
                       .inner = c.hidden_size,
                       .columns = c.selector_rank,
                       .output = BufferView("h_proj")});
  push(backend::DFlash2CandidateSelect{
      .logits = BufferView("draft_logits"),
      .hidden_proj = BufferView("h_proj"),
      .pred_codebook = WeightView("dflash2.selector.pred_codebook"),
      .succ_codebook = WeightView("dflash2.selector.succ_codebook"),
      .anchor_token = BufferView("anchor_token"),
      .chunk_max_scratch = BufferView("chunk_max"),
      .cand_ids_scratch = BufferView("cand_ids"),
      .cand_vals_scratch = BufferView("cand_vals"),
      .output = BufferView("draft_output"),
      .block_size = b,
      .vocab_size = c.vocabulary_size,
      .rank = c.selector_rank});

  backend::Allocation readback = buffers_.at("draft_output")->allocation();
  readback.size_bytes = static_cast<size_t>(draft_rows) * sizeof(int32_t);
  OMNI_RETURN_VAL_IF(
      !backend_->CreateExecutionPlan(backend::ScalarType::kBFloat16, nodes, readback, &draft_plan_),
      SetError("failed to capture DFlash2 resident draft plan"));
  return true;
}

bool DFlash2Drafter::Propose(const int32_t anchor_token, const int32_t max_draft_tokens,
                             std::vector<int32_t> *const draft_tokens, double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(draft_tokens == nullptr || elapsed_ms == nullptr || draft_plan_ == nullptr ||
                         max_draft_tokens <= 0,
                     SetError("invalid DFlash2Drafter::Propose arguments"));
  OMNI_RETURN_VAL_IF(!buffers_.at("anchor_token")->CopyFromHost(&anchor_token, sizeof(int32_t)),
                     SetError("failed to upload DFlash2 anchor token"));
  const int32_t draft_rows = block_size_ - 1;
  std::vector<int32_t> raw(static_cast<size_t>(draft_rows), 0);
  OMNI_RETURN_VAL_IF(
      !draft_plan_->Run(raw.size() * sizeof(int32_t), raw.data(), elapsed_ms),
      SetError("DFlash2 resident draft execution failed"));
  const int32_t keep = std::min(max_draft_tokens, draft_rows);
  draft_tokens->assign(raw.begin(), raw.begin() + keep);
  return true;
}

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime

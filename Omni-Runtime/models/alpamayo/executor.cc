#include "Omni-Runtime/models/alpamayo/executor.h"
#include "Omni-Runtime/models/alpamayo/model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <utility>

#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.h"
#include "Omni-Runtime/inference/common/logits_eval/logits_eval.h"
#include "Omni-Runtime/inference/common/text_stream/text_stream.h"
#include "Omni-Runtime/inference/generation/autoregressive_runner.h"
#include "Omni-Runtime/inference/sampling/sampler.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {
namespace {

uint16_t FloatToBFloat16Bits(const float value) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return 0x7FFFU;
  }
  const uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<uint16_t>((bits + rounding) >> 16U);
}

float BFloat16BitsToFloat(const uint16_t bits) {
  const uint32_t u32 = static_cast<uint32_t>(bits) << 16U;
  float value = 0.0F;
  std::memcpy(&value, &u32, sizeof(value));
  return value;
}

uint16_t FloatToHalfBits(const float value) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(bits));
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

float HalfBitsToFloat(const uint16_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000U) << 16U;
  const uint32_t exp = (static_cast<uint32_t>(bits) >> 10U) & 0x1FU;
  const uint32_t mant = static_cast<uint32_t>(bits) & 0x3FFU;
  uint32_t u32 = sign;
  if (exp == 0U) {
    if (mant != 0U) {
      float sub = static_cast<float>(mant) * (1.0F / 16777216.0F);
      std::memcpy(&u32, &sub, sizeof(u32));
      u32 |= sign;
    }
  } else if (exp == 31U) {
    u32 |= 0x7F800000U | (mant << 13U);
  } else {
    u32 |= ((exp + 112U) << 23U) | (mant << 13U);
  }
  float value = 0.0F;
  std::memcpy(&value, &u32, sizeof(value));
  return value;
}

uint64_t VisionPlanKey(const int32_t width, const int32_t height, const int32_t batch_count) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(batch_count) & 0xFFFFU) << 48U) |
         (static_cast<uint64_t>(static_cast<uint32_t>(width) & 0xFFFFFFU) << 24U) |
         static_cast<uint64_t>(static_cast<uint32_t>(height) & 0xFFFFFFU);
}

constexpr char kVisionPreprocessParamKey[] = "alpamayo_vision_preprocess";

struct VisionFrameOut final {
  std::vector<uint8_t> resized_rgb;
  int32_t input_width = 0;
  int32_t input_height = 0;
  int32_t resized_width = 0;
  int32_t resized_height = 0;
  int32_t merged_height = 0;
  int32_t merged_width = 0;
  int32_t merged_tokens = 0;
};

class VisionPreprocessParam final : public graph::Param {
public:
  const std::vector<AlpamayoCameraFrame> *frames() const {
    return frames_;
  }
  void set_frames(const std::vector<AlpamayoCameraFrame> *const frames) {
    frames_ = frames;
  }

  std::vector<VisionFrameOut> *prepared() const {
    return prepared_;
  }
  void set_prepared(std::vector<VisionFrameOut> *const prepared) {
    prepared_ = prepared;
  }

  int32_t factor() const {
    return factor_;
  }
  void set_factor(const int32_t factor) {
    factor_ = factor;
  }

  int32_t vision_min_pixels() const {
    return vision_min_pixels_;
  }
  void set_vision_min_pixels(const int32_t pixels) {
    vision_min_pixels_ = pixels;
  }

  int32_t vision_max_pixels() const {
    return vision_max_pixels_;
  }
  void set_vision_max_pixels(const int32_t pixels) {
    vision_max_pixels_ = pixels;
  }

  bool has_error() const {
    return has_error_.load(std::memory_order_acquire);
  }

  const std::string &error_message() const {
    return error_message_;
  }

  void ClearError() {
    has_error_.store(false, std::memory_order_release);
    error_message_.clear();
  }

  void RecordError(const std::string &message) {
    const std::lock_guard<std::mutex> lock(error_mutex_);
    if (!has_error_.load(std::memory_order_acquire)) {
      error_message_ = message;
      has_error_.store(true, std::memory_order_release);
    }
  }

private:
  const std::vector<AlpamayoCameraFrame> *frames_ = nullptr;
  std::vector<VisionFrameOut> *prepared_ = nullptr;
  int32_t factor_ = 32;
  int32_t vision_min_pixels_ = 163840;
  int32_t vision_max_pixels_ = 196608;
  std::atomic<bool> has_error_ = false;
  std::mutex error_mutex_;
  std::string error_message_;
};

class VisionPreprocessShardNode final : public graph::Node {
public:
  explicit VisionPreprocessShardNode(const size_t shard_index, const size_t shard_count)
      : shard_index_(shard_index), shard_count_(shard_count) {
  }

protected:
  graph::Status Run() final {
    const std::shared_ptr<VisionPreprocessParam> param =
        GetParam<VisionPreprocessParam>(kVisionPreprocessParamKey);
    OMNI_RETURN_VAL_IF_LOG(param == nullptr || param->frames() == nullptr ||
                               param->prepared() == nullptr || shard_count_ == 0U,
                           graph::InvalidArgumentStatus("invalid Alpamayo vision preprocess param"),
                           ERROR, "invalid Alpamayo vision preprocess param");
    const auto &frames = *param->frames();
    auto &prepared = *param->prepared();
    const int32_t factor = param->factor();
    const int32_t v_min = param->vision_min_pixels();
    const int32_t v_max = param->vision_max_pixels();

    for (size_t i = shard_index_; i < frames.size(); i += shard_count_) {
      if (param->has_error()) {
        return graph::Status();
      }
      const auto &frame = frames[i];
      std::vector<uint8_t> loaded_pixels;
      const std::vector<uint8_t> *rgb_ptr = &frame.rgb_pixels;
      int32_t src_w = frame.width_pixels;
      int32_t src_h = frame.height_pixels;
      if (rgb_ptr->empty()) {
        if (frame.image_path.empty()) {
          param->RecordError("camera frame has neither image_path nor rgb_pixels");
          return graph::InvalidArgumentStatus("missing camera frame image");
        }
        if (!ImagePreprocessor::LoadImage(frame.image_path, &loaded_pixels, &src_w, &src_h)) {
          param->RecordError("failed to load camera image: " + frame.image_path);
          return graph::InvalidArgumentStatus("failed to load camera image");
        }
        rgb_ptr = &loaded_pixels;
      }
      if (src_w <= 0 || src_h <= 0 ||
          rgb_ptr->size() != static_cast<size_t>(src_w) * src_h * 3U) {
        param->RecordError("invalid camera image dimensions or pixel buffer size");
        return graph::InvalidArgumentStatus("invalid camera image dimensions");
      }
      const bool is_front_primary = (frame.camera_id == 1 || frame.camera_id == 6);
      const int32_t default_min_pix = is_front_primary ? v_min : (v_min / 2);
      const int32_t default_max_pix = is_front_primary ? v_max : (v_max / 2);
      const int32_t min_pix = frame.min_pixels > 0 ? frame.min_pixels : default_min_pix;
      const int32_t max_pix = frame.max_pixels > 0 ? frame.max_pixels : default_max_pix;
      int32_t dst_h = 0;
      int32_t dst_w = 0;
      if (!AlpamayoProcessor::SmartResize(src_h, src_w, factor, min_pix, max_pix, &dst_h, &dst_w)) {
        param->RecordError("failed to compute Cosmos3-Edge smart_resize dimensions");
        return graph::InvalidArgumentStatus("smart_resize failed");
      }
      VisionFrameOut &entry = prepared[i];
      entry.input_width = src_w;
      entry.input_height = src_h;
      entry.resized_width = dst_w;
      entry.resized_height = dst_h;
      entry.merged_height = dst_h / factor;
      entry.merged_width = dst_w / factor;
      entry.merged_tokens = entry.merged_height * entry.merged_width;
      if (src_w == dst_w && src_h == dst_h) {
        entry.resized_rgb = *rgb_ptr;
      } else if (!ImagePreprocessor::ResizeRgbBicubic(*rgb_ptr, src_w, src_h, dst_w, dst_h,
                                                      &entry.resized_rgb)) {
        param->RecordError("failed to bicubic-resize Alpamayo camera frame");
        return graph::InvalidArgumentStatus("bicubic resize failed");
      }
    }
    return graph::Status();
  }

private:
  size_t shard_index_ = 0U;
  size_t shard_count_ = 1U;
};

} // namespace

AlpamayoExecutor::AlpamayoExecutor(const AlpamayoModel &model)
    : model_(model), graph_config_(model.graph_config()) {
}

AlpamayoExecutor::~AlpamayoExecutor() {
  if (context_ != nullptr && context_->vision_preprocess_pipeline != nullptr) {
    static_cast<void>(context_->vision_preprocess_pipeline->Destroy());
  }
}

backend::ScalarType AlpamayoExecutor::RuntimeScalarType() const {
  const ModelWeightType type = model_.data().config.compute_type();
  if (type == ModelWeightType::kFloat16) {
    return backend::ScalarType::kFloat16;
  }
  if (type == ModelWeightType::kBFloat16) {
    return backend::ScalarType::kBFloat16;
  }
  return backend::ScalarType::kFloat32;
}

size_t AlpamayoExecutor::RuntimeElementSize() const {
  return backend::ElementBytes(RuntimeScalarType());
}

bool AlpamayoExecutor::Init() {
  ClearError();
  if (context_ != nullptr && context_->vision_preprocess_pipeline != nullptr) {
    static_cast<void>(context_->vision_preprocess_pipeline->Destroy());
  }
  context_ = std::make_unique<ExecutionContext>();
  state_ = RequestState{};
  context_->gpu_memory_bytes = model_.data().gpu_memory_bytes;
  OMNI_RETURN_VAL_IF(!model_.data().has_weights_loaded ||
                         !context_->compute_timer.Initialize(model_.data().backend) ||
                         !AllocateKvCache(model_.data().config.max_context_tokens()) ||
                         !AllocateWorkspaces() || !InitVisionPreprocessPipeline(),
                     SetError(error_message().empty()
                                  ? "failed to initialize Alpamayo compute storage"
                                  : error_message()));
  if (model_.dflash2_model() != nullptr && model_.dflash2_model()->IsLoaded()) {
    const int32_t requested_block = model_.data().config.draft_block_size();
    const int32_t effective_block =
        std::clamp(requested_block, 2, model_.dflash2_model()->config().block_size);
    auto drafter = std::make_unique<AlpamayoDFlash2Drafter>(*model_.dflash2_model());
    OMNI_RETURN_VAL_IF(
        !drafter->Init(model_.data().backend, View("token_embd.weight"),
                       View(model_.output_weight_name()), effective_block, state_.cache_capacity,
                       &context_->gpu_memory_bytes),
        SetError(drafter->error_message()));
    context_->dflash2 = std::move(drafter);
  }
  context_->gpu_memory_bytes += model_.data().backend->compute_workspace_bytes();
  OMNI_RETURN_VAL_IF(!BuildDecodePlan(),
                     SetError(error_message().empty() ? graph_config_.error_message()
                                                      : error_message()));
  return true;
}

bool AlpamayoExecutor::InitVisionPreprocessPipeline() {
  const std::shared_ptr<graph::Pipeline> pipeline = graph::PipelineFactory::Create();
  OMNI_RETURN_VAL_IF(pipeline == nullptr || !pipeline->set_name("alpamayo_vision_preprocess") ||
                         !pipeline->set_thread_count(kVisionPreprocessThreads) ||
                         !pipeline->CreateParam<VisionPreprocessParam>(kVisionPreprocessParamKey,
                                                                       true)
                              .ok(),
                     SetError("failed to configure Alpamayo vision preprocess graph pipeline"));
  for (int32_t shard = 0; shard < kVisionPreprocessThreads; ++shard) {
    graph::NodeInfo info;
    info.name = "vision_shard_" + std::to_string(shard);
    const auto node = pipeline->RegisterNode<VisionPreprocessShardNode>(
        info, static_cast<size_t>(shard), static_cast<size_t>(kVisionPreprocessThreads));
    OMNI_RETURN_VAL_IF(node == nullptr,
                       SetError("failed to register Alpamayo vision preprocess shard node"));
  }
  OMNI_RETURN_VAL_IF(!pipeline->Init().ok(),
                     SetError("failed to initialize Alpamayo vision preprocess graph pipeline"));
  context_->vision_preprocess_pipeline = pipeline;
  return true;
}

bool AlpamayoExecutor::AllocateKvCache(const int32_t capacity) {
  OMNI_RETURN_VAL_IF(capacity <= 0, SetError("invalid KV cache capacity"));
  const auto &t = model_.data().model_config.text;
  const size_t elem = RuntimeElementSize();
  const size_t cache_bytes = static_cast<size_t>(t.layer_count) * capacity *
                             t.key_value_head_count * t.head_size * elem;
  state_.key_cache =
      memory::Buffer::CreateDeviceBuffer<uint8_t>(model_.data().backend, cache_bytes);
  state_.value_cache =
      memory::Buffer::CreateDeviceBuffer<uint8_t>(model_.data().backend, cache_bytes);
  state_.decode_cache_position =
      memory::Buffer::CreateDeviceBuffer<int32_t>(model_.data().backend, 1U);
  OMNI_RETURN_VAL_IF(state_.key_cache == nullptr || state_.value_cache == nullptr ||
                         state_.decode_cache_position == nullptr,
                     SetError("failed to allocate Alpamayo KV cache"));
  state_.cache_capacity = capacity;
  context_->gpu_memory_bytes +=
      state_.key_cache->size_bytes() + state_.value_cache->size_bytes() +
      state_.decode_cache_position->size_bytes();
  return true;
}

bool AlpamayoExecutor::AllocateWorkspaces() {
  const auto &backend = model_.data().backend;
  const auto &t = model_.data().model_config.text;
  const auto &e = model_.data().model_config.expert;
  const auto &a = model_.data().model_config.action_space;
  const size_t cap = static_cast<size_t>(state_.cache_capacity);
  const size_t elem = RuntimeElementSize();
  auto alloc = [this, &backend](const size_t bytes, memory::BufferPtr *const out) {
    *out = memory::Buffer::CreateDeviceBuffer<uint8_t>(backend, bytes);
    OMNI_RETURN_VAL_IF(*out == nullptr, false);
    context_->gpu_memory_bytes += (*out)->size_bytes();
    return true;
  };

  auto &lw = context_->language_workspaces;
  const size_t query_size = static_cast<size_t>(t.query_head_count) * t.head_size;
  const size_t kv_size = static_cast<size_t>(t.key_value_head_count) * t.head_size;
  const size_t decode_partitions = (cap + 127U) / 128U;
  const size_t decode_partial_floats =
      decode_partitions * static_cast<size_t>(t.query_head_count) *
      static_cast<size_t>(t.head_size + 2);
  OMNI_RETURN_VAL_IF(!alloc(cap * sizeof(int32_t), &lw.tokens) ||
                         !alloc(cap * 3U * sizeof(int32_t), &lw.positions) ||
                         !alloc(cap * t.hidden_size * elem, &lw.hidden) ||
                         !alloc(cap * t.hidden_size * elem, &lw.normalized) ||
                         !alloc(cap * query_size * elem, &lw.query) ||
                         !alloc(cap * kv_size * elem, &lw.key) ||
                         !alloc(cap * query_size * elem, &lw.query_rotated) ||
                         !alloc(cap * kv_size * elem, &lw.key_rotated) ||
                         !alloc(cap * kv_size * elem, &lw.value) ||
                         !alloc(cap * query_size * elem, &lw.attention) ||
                         !alloc(cap * t.hidden_size * elem, &lw.projected) ||
                         !alloc(cap * t.feed_forward_size * elem, &lw.ffn_hidden) ||
                         !alloc(static_cast<size_t>(kMaxVerifyTokens) * t.vocabulary_size * elem,
                                &lw.logits) ||
                         !alloc(static_cast<size_t>(kMaxVerifyTokens) * sizeof(int32_t),
                                &lw.sample) ||
                         !alloc(decode_partial_floats * sizeof(float), &lw.decode_partials),
                     SetError("failed to allocate Alpamayo language workspaces"));
  if (model_.dflash2_model() != nullptr && model_.dflash2_model()->IsLoaded()) {
    const size_t tap_count = model_.dflash2_model()->config().target_layer_ids.size();
    OMNI_RETURN_VAL_IF(!alloc(cap * tap_count * t.hidden_size * sizeof(uint16_t),
                              &lw.tapped_hidden),
                       SetError("failed to allocate Alpamayo DFlash2 tapped hidden buffer"));
  }

  if (e.is_enabled) {
    auto &ew = context_->expert_workspaces;
    const size_t n = static_cast<size_t>(a.num_waypoints);
    const size_t fourier_dim =
        static_cast<size_t>(a.action_dim + 1) * e.action_in_num_fourier_feats;
    const size_t eq_size = static_cast<size_t>(e.query_head_count) * e.head_size;
    const size_t ekv_size = static_cast<size_t>(e.key_value_head_count) * e.head_size;
    OMNI_RETURN_VAL_IF(!alloc(n * a.action_dim * elem, &ew.action) ||
                           !alloc(n * fourier_dim * elem, &ew.fourier) ||
                           !alloc(n * e.hidden_size * elem, &ew.hidden) ||
                           !alloc(n * e.hidden_size * elem, &ew.normalized) ||
                           !alloc(n * eq_size * elem, &ew.query) ||
                           !alloc(n * ekv_size * elem, &ew.key) ||
                           !alloc(n * eq_size * elem, &ew.query_rotated) ||
                           !alloc(n * ekv_size * elem, &ew.key_rotated) ||
                           !alloc(n * ekv_size * elem, &ew.value) ||
                           !alloc(n * 3U * sizeof(int32_t), &ew.positions) ||
                           !alloc(sizeof(int32_t), &ew.cache_position) ||
                           !alloc(n * eq_size * elem, &ew.attention) ||
                           !alloc(n * e.hidden_size * elem, &ew.projected) ||
                           !alloc(n * e.feed_forward_size * elem, &ew.ffn_hidden) ||
                           !alloc(n * a.action_dim * elem, &ew.velocity),
                       SetError("failed to allocate Alpamayo expert workspaces"));
  }
  return EnsureVisionWorkspaces(model_.data().model_config.vision.max_pixels);
}

bool AlpamayoExecutor::EnsureVisionWorkspaces(const int32_t required_total_pixels) {
  auto &vw = context_->vision_workspaces;
  if (required_total_pixels <= vw.max_total_pixels && vw.source != nullptr) {
    return true;
  }
  const auto &backend = model_.data().backend;
  const auto &v = model_.data().model_config.vision;
  const int32_t patch_area = v.patch_size * v.patch_size;
  const int32_t max_tokens = (required_total_pixels + patch_area - 1) / patch_area;
  const int32_t merge_area = v.spatial_merge_size * v.spatial_merge_size;
  const int32_t max_merged = std::max(1, (max_tokens + merge_area - 1) / merge_area);
  const size_t elem = RuntimeElementSize();
  const size_t patch_dim = static_cast<size_t>(patch_area) * 3U;

  // Clear cached vision graphs because buffer addresses are changing.
  context_->vision_plans.clear();

  auto alloc = [&backend](const size_t bytes, memory::BufferPtr *const out) {
    *out = memory::Buffer::CreateDeviceBuffer<uint8_t>(backend, bytes);
    return *out != nullptr;
  };
  OMNI_RETURN_VAL_IF(
      !alloc(static_cast<size_t>(required_total_pixels) * 3U, &vw.source) ||
          !alloc(static_cast<size_t>(max_tokens) * patch_dim * elem, &vw.patches) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.patch_embedding) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.hidden) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.residual) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.normalized) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.query) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.key) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.value) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.attention) ||
          !alloc(static_cast<size_t>(max_tokens) * v.hidden_size * elem, &vw.projected) ||
          !alloc(static_cast<size_t>(max_tokens) * v.feed_forward_size * elem, &vw.feed_forward) ||
          !alloc(static_cast<size_t>(max_merged) * v.projector_hidden_size * elem,
                 &vw.projector_hidden) ||
          !alloc(static_cast<size_t>(max_merged) * v.projection_size * elem, &vw.embedding),
      SetError("failed to allocate Alpamayo vision workspaces"));
  vw.max_total_pixels = required_total_pixels;
  vw.max_total_tokens = max_tokens;
  return true;
}

bool AlpamayoExecutor::EnsureBatchedCotWorkspaces(const int32_t batch_count,
                                                  const int32_t max_suffix_tokens) {
  OMNI_RETURN_VAL_IF(batch_count <= 0 || batch_count > kMaxBatchedSamples ||
                         max_suffix_tokens <= 0,
                     SetError("invalid batched CoT workspace dimensions"));
  auto &bw = context_->batched_cot_workspaces;
  if (batch_count <= bw.allocated_batch && max_suffix_tokens <= bw.max_suffix_tokens &&
      bw.suffix_key_cache != nullptr) {
    return true;
  }
  const int32_t alloc_batch = std::max(batch_count, bw.allocated_batch);
  const int32_t alloc_suffix = std::max(max_suffix_tokens, bw.max_suffix_tokens);
  const auto &backend = model_.data().backend;
  const auto &t = model_.data().model_config.text;
  const size_t elem = RuntimeElementSize();
  const size_t kv_size = static_cast<size_t>(t.key_value_head_count) * t.head_size;
  const size_t suffix_bytes =
      static_cast<size_t>(t.layer_count) * alloc_batch * alloc_suffix * kv_size * elem;

  // Buffer addresses change on growth; drop cached batched plans so they re-bind cleanly.
  context_->batched_cot_plans.clear();
  auto alloc = [&backend](const size_t bytes, memory::BufferPtr *const out) {
    *out = memory::Buffer::CreateDeviceBuffer<uint8_t>(backend, bytes);
    return *out != nullptr;
  };
  OMNI_RETURN_VAL_IF(
      !alloc(suffix_bytes, &bw.suffix_key_cache) || !alloc(suffix_bytes, &bw.suffix_value_cache) ||
          !alloc(static_cast<size_t>(alloc_batch) * sizeof(int32_t), &bw.tokens) ||
          !alloc(static_cast<size_t>(alloc_batch) * 3U * sizeof(int32_t), &bw.positions) ||
          !alloc(sizeof(int32_t), &bw.prefix_length) || !alloc(sizeof(int32_t), &bw.suffix_step) ||
          !alloc(2U * sizeof(float), &bw.sampling_params) ||
          !alloc(sizeof(uint64_t), &bw.seed_buffer) ||
          !alloc(static_cast<size_t>(alloc_batch) * t.vocabulary_size * elem, &bw.logits),
      SetError("failed to allocate Alpamayo batched CoT workspaces"));
  bw.allocated_batch = alloc_batch;
  bw.max_suffix_tokens = alloc_suffix;
  return true;
}

bool AlpamayoExecutor::ResetState() {
  state_.used_token_count = 0;
  state_.next_rope_position = 0;
  state_.pending_token_id = -1;
  state_.last_verify_count = 0;
  state_.pending_verify_tokens.clear();
  state_.cached_tokens.clear();
  state_.cached_single_image_path.clear();
  if (context_ != nullptr && context_->dflash2 != nullptr) {
    OMNI_RETURN_VAL_IF(!context_->dflash2->Reset(), SetError(context_->dflash2->error_message()));
  }
  return true;
}

bool AlpamayoExecutor::BuildDecodePlan() {
  OperatorGraphBindings bindings;
  OMNI_RETURN_VAL_IF(!BuildLanguageBindings(1, true, false, &bindings),
                     SetError("failed to bind Alpamayo decode graph"));
  const OperatorIterationBinder bind_layer =
      [this](const std::string &variable, const int32_t layer,
             OperatorGraphBindings *const iteration) {
        return BindLanguageLayer(variable, layer, iteration);
      };
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"embedding", "language"}, bindings, bind_layer,
                                                   &nodes),
                     false);
  backend::Allocation readback = context_->language_workspaces.sample->allocation();
  readback.size_bytes = sizeof(int32_t);
  OMNI_RETURN_VAL_IF(!model_.data().backend->CreateExecutionPlan(RuntimeScalarType(), nodes,
                                                                 readback, &context_->decode_plan),
                     SetError("failed to build Alpamayo decode execution plan"));
  return true;
}

bool AlpamayoExecutor::PrepareVerifyPlan(const int32_t token_count) {
  OMNI_RETURN_VAL_IF(token_count < 2 || token_count > kMaxVerifyTokens,
                     SetError("invalid Alpamayo verify token count"));
  if (context_->verify_plans[static_cast<size_t>(token_count)] != nullptr) {
    return true;
  }
  OperatorGraphBindings bindings;
  OMNI_RETURN_VAL_IF(!BuildLanguageBindings(token_count, false, true, &bindings),
                     SetError("failed to bind Alpamayo verify graph"));
  const OperatorIterationBinder bind_layer =
      [this](const std::string &variable, const int32_t layer,
             OperatorGraphBindings *const iteration) {
        return BindLanguageLayer(variable, layer, iteration);
      };
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"embedding", "language"}, bindings, bind_layer,
                                                   &nodes),
                     SetError(graph_config_.error_message()));
  backend::Allocation readback = context_->language_workspaces.sample->allocation();
  readback.size_bytes = static_cast<size_t>(token_count) * sizeof(int32_t);
  OMNI_RETURN_VAL_IF(!model_.data().backend->CreateExecutionPlan(
                         RuntimeScalarType(), nodes, readback,
                         &context_->verify_plans[static_cast<size_t>(token_count)]),
                     SetError("failed to build Alpamayo verify execution plan"));
  return true;
}

bool AlpamayoExecutor::GetOrBuildBatchedCotPlan(const int32_t batch_count,
                                                backend::ExecutionPlan **const plan_out) {
  OMNI_RETURN_VAL_IF(plan_out == nullptr || batch_count <= 0 || batch_count > kMaxBatchedSamples,
                     SetError("invalid Alpamayo batched CoT plan arguments"));
  const auto existing = context_->batched_cot_plans.find(batch_count);
  if (existing != context_->batched_cot_plans.end()) {
    *plan_out = existing->second.get();
    return true;
  }
  OperatorGraphBindings bindings;
  OMNI_RETURN_VAL_IF(!BuildBatchedLanguageBindings(batch_count, &bindings), false);
  const OperatorIterationBinder bind_layer =
      [this](const std::string &variable, const int32_t layer,
             OperatorGraphBindings *const iteration) {
        return BindBatchedLanguageLayer(variable, layer, iteration);
      };
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"batched_language"}, bindings, bind_layer,
                                                   &nodes),
                     SetError(graph_config_.error_message()));
  backend::Allocation readback = context_->batched_cot_workspaces.tokens->allocation();
  readback.size_bytes = static_cast<size_t>(batch_count) * sizeof(int32_t);
  std::unique_ptr<backend::ExecutionPlan> plan;
  OMNI_RETURN_VAL_IF(!model_.data().backend->CreateExecutionPlan(RuntimeScalarType(), nodes,
                                                                 readback, &plan),
                     SetError("failed to compile Alpamayo batched CoT execution plan"));
  *plan_out = plan.get();
  context_->batched_cot_plans.emplace(batch_count, std::move(plan));
  return true;
}

bool AlpamayoExecutor::GetOrBuildVisionPlan(const int32_t resized_width,
                                            const int32_t resized_height, const int32_t batch_count,
                                            backend::ExecutionPlan **const plan_out) {
  OMNI_RETURN_VAL_IF(plan_out == nullptr || batch_count <= 0, SetError("vision plan output is null"));
  const uint64_t key = VisionPlanKey(resized_width, resized_height, batch_count);
  const auto existing = context_->vision_plans.find(key);
  if (existing != context_->vision_plans.end()) {
    *plan_out = existing->second.get();
    return true;
  }
  OperatorGraphBindings bindings;
  OMNI_RETURN_VAL_IF(!BuildVisionBindings(resized_width, resized_height, batch_count, &bindings),
                     false);
  std::vector<backend::ComputeNode> nodes;
  OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"vision"}, bindings, {}, &nodes),
                     SetError(graph_config_.error_message()));
  backend::Allocation readback = context_->vision_workspaces.embedding->allocation();
  readback.size_bytes = sizeof(uint32_t);
  std::unique_ptr<backend::ExecutionPlan> plan;
  OMNI_RETURN_VAL_IF(!model_.data().backend->CreateExecutionPlan(RuntimeScalarType(), nodes,
                                                                 readback, &plan),
                     SetError("failed to compile Alpamayo vision execution plan"));
  *plan_out = plan.get();
  context_->vision_plans.emplace(key, std::move(plan));
  return true;
}

bool AlpamayoExecutor::EncodeImages(const std::vector<AlpamayoCameraFrame> &frames,
                                    EncodedVisionBatch *const batch) {
  OMNI_RETURN_VAL_IF(batch == nullptr || context_ == nullptr ||
                         context_->vision_preprocess_pipeline == nullptr,
                     SetError("vision batch output or pipeline is null"));
  *batch = EncodedVisionBatch{};
  if (frames.empty()) {
    return true;
  }
  const auto &v = model_.data().model_config.vision;
  const int32_t factor = v.patch_size * v.spatial_merge_size;
  const size_t elem = RuntimeElementSize();
  const size_t row_bytes = static_cast<size_t>(v.projection_size) * elem;

  // Step 1: Parallel JPEG decode + bicubic SmartResize via resident Omni-Runtime/graph Pipeline.
  std::vector<VisionFrameOut> prepared(frames.size());
  const std::shared_ptr<VisionPreprocessParam> param =
      context_->vision_preprocess_pipeline->GetParam<VisionPreprocessParam>(
          kVisionPreprocessParamKey);
  OMNI_RETURN_VAL_IF(param == nullptr, SetError("missing Alpamayo vision preprocess param"));
  param->ClearError();
  param->set_frames(&frames);
  param->set_prepared(&prepared);
  param->set_factor(factor);
  param->set_vision_min_pixels(v.min_pixels);
  param->set_vision_max_pixels(v.max_pixels);
  const graph::Status pipe_status = context_->vision_preprocess_pipeline->Run();
  OMNI_RETURN_VAL_IF(!pipe_status.ok() || param->has_error(),
                     SetError(param->has_error() ? param->error_message()
                                                 : "Alpamayo vision preprocess pipeline failed"));

  // Step 2: Group identical-resolution frames for batched GPU Vision execution (e.g. 10 front +
  // 12 surround -> only 2 GPU graph launches instead of 22 per-frame host syncs).
  struct ResolutionGroup final {
    int32_t width = 0;
    int32_t height = 0;
    std::vector<size_t> frame_indices;
  };
  std::vector<ResolutionGroup> groups;
  std::vector<int32_t> frame_token_offsets(frames.size(), 0);
  int32_t total_merged_tokens = 0;
  for (size_t i = 0U; i < prepared.size(); ++i) {
    const auto &entry = prepared[i];
    frame_token_offsets[i] = total_merged_tokens;
    total_merged_tokens += entry.merged_tokens;
    bool is_found = false;
    for (auto &group : groups) {
      if (group.width == entry.resized_width && group.height == entry.resized_height) {
        group.frame_indices.push_back(i);
        is_found = true;
        break;
      }
    }
    if (!is_found) {
      ResolutionGroup created;
      created.width = entry.resized_width;
      created.height = entry.resized_height;
      created.frame_indices.push_back(i);
      groups.push_back(std::move(created));
    }
  }

  int32_t max_group_pixels = 0;
  for (const auto &group : groups) {
    const int32_t group_pixels =
        static_cast<int32_t>(group.frame_indices.size()) * group.width * group.height;
    max_group_pixels = std::max(max_group_pixels, group_pixels);
  }
  OMNI_RETURN_VAL_IF(!EnsureVisionWorkspaces(max_group_pixels), false);

  batch->concatenated_embeddings = memory::Buffer::CreateDeviceBuffer<uint8_t>(
      model_.data().backend, static_cast<size_t>(total_merged_tokens) * row_bytes);
  OMNI_RETURN_VAL_IF(batch->concatenated_embeddings == nullptr,
                     SetError("failed to allocate Alpamayo multi-frame vision output buffer"));
  batch->image_spans.resize(prepared.size());
  for (size_t i = 0U; i < prepared.size(); ++i) {
    auto &span = batch->image_spans[i];
    span.token_offset = frame_token_offsets[i];
    span.token_count = prepared[i].merged_tokens;
    span.merged_grid_height = prepared[i].merged_height;
    span.merged_grid_width = prepared[i].merged_width;
  }
  batch->first_input_size = {prepared[0].input_width, prepared[0].input_height};
  batch->first_resized_size = {prepared[0].resized_width, prepared[0].resized_height};

  // Step 3: Execute one batched Vision CUDA Graph per resolution group and scatter D2D in order.
  double total_vision_ms = 0.0;
  std::vector<uint8_t> packed_rgb;
  for (const auto &group : groups) {
    const int32_t batch_size = static_cast<int32_t>(group.frame_indices.size());
    const size_t single_frame_bytes = static_cast<size_t>(group.width) * group.height * 3U;
    packed_rgb.resize(single_frame_bytes * static_cast<size_t>(batch_size));
    for (int32_t b = 0; b < batch_size; ++b) {
      const auto &src = prepared[group.frame_indices[static_cast<size_t>(b)]].resized_rgb;
      std::memcpy(packed_rgb.data() + static_cast<size_t>(b) * single_frame_bytes, src.data(),
                  single_frame_bytes);
    }

    backend::ExecutionPlan *plan = nullptr;
    OMNI_RETURN_VAL_IF(!GetOrBuildVisionPlan(group.width, group.height, batch_size, &plan), false);
    double group_ms = 0.0;
    uint32_t sync_sentinel = 0U;
    OMNI_RETURN_VAL_IF(
        !context_->vision_workspaces.source->CopyFromHost(packed_rgb.data(), packed_rgb.size()) ||
            !plan->Run(sizeof(sync_sentinel), &sync_sentinel, &group_ms),
        SetError("Alpamayo batched vision encoder execution failed"));
    total_vision_ms += group_ms;

    const int32_t tokens_per_frame =
        prepared[group.frame_indices.front()].merged_tokens;
    const size_t frame_embed_bytes = static_cast<size_t>(tokens_per_frame) * row_bytes;
    for (int32_t b = 0; b < batch_size; ++b) {
      const size_t orig_idx = group.frame_indices[static_cast<size_t>(b)];
      const memory::BufferPtr src_view = memory::Buffer::CreateDeviceBufferView(
          context_->vision_workspaces.embedding, static_cast<size_t>(b) * frame_embed_bytes,
          frame_embed_bytes);
      const memory::BufferPtr dst_view = memory::Buffer::CreateDeviceBufferView(
          batch->concatenated_embeddings,
          static_cast<size_t>(frame_token_offsets[orig_idx]) * row_bytes, frame_embed_bytes);
      OMNI_RETURN_VAL_IF(src_view == nullptr || dst_view == nullptr ||
                             !dst_view->CopyFromBuffer(*src_view),
                         SetError("failed to scatter batched Alpamayo vision embeddings"));
    }
  }
  batch->total_vision_tokens = total_merged_tokens;
  batch->elapsed_ms = total_vision_ms;
  return true;
}

bool AlpamayoExecutor::RunPrefill(const AlpamayoPreparedPrompt &prompt,
                                  const EncodedVisionBatch &vision,
                                  const bool enable_prefix_cache,
                                  const std::string &single_image_path,
                                  int32_t *const first_token_id, int32_t *const prefill_delta,
                                  int32_t *const cached_prefix, double *const prefill_time_ms) {
  OMNI_RETURN_VAL_IF(first_token_id == nullptr || prefill_delta == nullptr ||
                         cached_prefix == nullptr || prefill_time_ms == nullptr,
                     SetError("prefill outputs are null"));
  const int32_t count = static_cast<int32_t>(prompt.tokens.size());
  OMNI_RETURN_VAL_IF(count <= 0 || count > state_.cache_capacity,
                     SetError("prompt length exceeds KV cache capacity"));

  int32_t prefix_match = 0;
  if (enable_prefix_cache && !state_.cached_tokens.empty()) {
    const int32_t max_match = std::min(static_cast<int32_t>(state_.cached_tokens.size()),
                                       std::min(state_.used_token_count, count - 1));
    while (prefix_match < max_match &&
           state_.cached_tokens[static_cast<size_t>(prefix_match)] ==
               prompt.tokens[static_cast<size_t>(prefix_match)]) {
      ++prefix_match;
    }
    if (!prompt.image_spans.empty()) {
      const int32_t first_img = prompt.image_spans.front().token_offset;
      if (prefix_match > first_img &&
          (prompt.image_spans.size() > 1U || single_image_path != state_.cached_single_image_path ||
           prefix_match < first_img + prompt.image_spans.front().token_count)) {
        prefix_match = first_img;
      }
    }
  }
  state_.used_token_count = prefix_match;
  const int32_t delta = count - prefix_match;

  OperatorGraphBindings bindings;
  OMNI_RETURN_VAL_IF(!BuildLanguageBindings(delta, false, false, &bindings),
                     SetError("failed to bind Alpamayo prefill graph"));
  const OperatorIterationBinder bind_layer =
      [this](const std::string &variable, const int32_t layer,
             OperatorGraphBindings *const iteration) {
        return BindLanguageLayer(variable, layer, iteration);
      };
  std::vector<backend::ComputeNode> embedding_nodes;
  std::vector<backend::ComputeNode> language_nodes;
  OMNI_RETURN_VAL_IF(
      !graph_config_.AppendSections({"embedding"}, bindings, bind_layer, &embedding_nodes) ||
          !graph_config_.AppendSections({"language"}, bindings, bind_layer, &language_nodes),
      SetError(graph_config_.error_message()));
  OMNI_RETURN_VAL_IF(
      !context_->embedding_graph.Prepare("alpamayo/embedding", model_.data().backend,
                                         RuntimeScalarType(), embedding_nodes) ||
          !context_->language_graph.Prepare("alpamayo/language", model_.data().backend,
                                            RuntimeScalarType(), language_nodes),
      SetError("failed to prepare Alpamayo prefill operator graphs"));

  std::vector<int32_t> delta_positions(static_cast<size_t>(delta) * 3U);
  for (int32_t axis = 0; axis < 3; ++axis) {
    std::copy_n(prompt.positions.begin() + static_cast<size_t>(axis) * count + prefix_match, delta,
                delta_positions.begin() + static_cast<size_t>(axis) * delta);
  }
  const auto &ws = context_->language_workspaces;
  OMNI_RETURN_VAL_IF(
      !context_->compute_timer.Start() ||
          !ws.tokens->CopyFromHost(prompt.tokens.data() + prefix_match,
                                   static_cast<size_t>(delta) * sizeof(int32_t)) ||
          !ws.positions->CopyDataFromVector(delta_positions) || !context_->embedding_graph.Run(),
      SetError("Alpamayo embedding graph failed: " + context_->embedding_graph.error_message()));

  // Scatter each encoded camera frame's embeddings into its exact <|image_pad|> span.
  if (vision.concatenated_embeddings != nullptr && !prompt.image_spans.empty()) {
    const size_t row_bytes =
        static_cast<size_t>(model_.data().model_config.text.hidden_size) * RuntimeElementSize();
    int32_t src_token_offset = 0;
    for (const auto &span : prompt.image_spans) {
      if (span.token_offset >= prefix_match) {
        const size_t copy_bytes = static_cast<size_t>(span.token_count) * row_bytes;
        const memory::BufferPtr src_view = memory::Buffer::CreateDeviceBufferView(
            vision.concatenated_embeddings, static_cast<size_t>(src_token_offset) * row_bytes,
            copy_bytes);
        const memory::BufferPtr dst_view = memory::Buffer::CreateDeviceBufferView(
            ws.hidden, static_cast<size_t>(span.token_offset - prefix_match) * row_bytes,
            copy_bytes);
        OMNI_RETURN_VAL_IF(src_view == nullptr || dst_view == nullptr ||
                               !dst_view->CopyFromBuffer(*src_view),
                           SetError("failed to scatter Alpamayo vision embeddings into prompt"));
      }
      src_token_offset += span.token_count;
    }
  }

  OMNI_RETURN_VAL_IF(
      !context_->language_graph.Run() || !context_->compute_timer.Stop(prefill_time_ms) ||
          !ws.sample->CopyToHost(sizeof(*first_token_id), first_token_id),
      SetError("Alpamayo language prefill failed: " + context_->language_graph.error_message()));

  if (context_->dflash2 != nullptr && ws.tapped_hidden != nullptr) {
    OMNI_RETURN_VAL_IF(!context_->dflash2->RewindTo(prefix_match) ||
                           !context_->dflash2->AppendContext(ws.tapped_hidden->view(), delta),
                       SetError(context_->dflash2->error_message()));
  }

  state_.used_token_count = count;
  state_.cached_tokens = prompt.tokens;
  state_.cached_single_image_path = prompt.image_spans.size() == 1U ? single_image_path : "";
  state_.pending_token_id = *first_token_id;
  state_.next_rope_position = prompt.next_rope_position;
  const int32_t next_pos[3] = {state_.next_rope_position, state_.next_rope_position,
                               state_.next_rope_position};
  OMNI_RETURN_VAL_IF(!ws.positions->CopyFromHost(next_pos, sizeof(next_pos)) ||
                         !state_.decode_cache_position->CopyFromHost(
                             &state_.used_token_count, sizeof(state_.used_token_count)),
                     SetError("failed to initialize Alpamayo resident decode positions"));
  *prefill_delta = delta;
  *cached_prefix = prefix_match;
  return true;
}

bool AlpamayoExecutor::RunDecodeStep(int32_t *const token, double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(token == nullptr || elapsed_ms == nullptr || context_ == nullptr ||
                         context_->decode_plan == nullptr ||
                         state_.used_token_count >= state_.cache_capacity ||
                         !context_->decode_plan->Run(sizeof(*token), token, elapsed_ms),
                     SetError("Alpamayo decode execution plan failed"));
  if (context_->dflash2 != nullptr && context_->language_workspaces.tapped_hidden != nullptr) {
    OMNI_RETURN_VAL_IF(
        !context_->dflash2->AppendContext(context_->language_workspaces.tapped_hidden->view(), 1),
        SetError(context_->dflash2->error_message()));
  }
  if (state_.pending_token_id >= 0) {
    state_.cached_tokens.push_back(state_.pending_token_id);
  }
  state_.pending_token_id = *token;
  ++state_.used_token_count;
  ++state_.next_rope_position;
  return true;
}

bool AlpamayoExecutor::RunVerifyStep(const std::vector<int32_t> &input_tokens,
                                     std::vector<int32_t> *const predictions,
                                     double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(predictions == nullptr || elapsed_ms == nullptr || context_ == nullptr,
                     SetError("invalid Alpamayo verify step outputs"));
  const int32_t count = static_cast<int32_t>(input_tokens.size());
  OMNI_RETURN_VAL_IF(count < 2 || count > kMaxVerifyTokens ||
                         state_.used_token_count + count > state_.cache_capacity,
                     SetError("Alpamayo verify batch exceeds capacity or bounds"));
  OMNI_RETURN_VAL_IF(!PrepareVerifyPlan(count), false);

  state_.last_verify_count = count;
  state_.pending_verify_tokens = input_tokens;
  std::vector<int32_t> positions(static_cast<size_t>(count) * 3U);
  for (int32_t axis = 0; axis < 3; ++axis) {
    for (int32_t i = 0; i < count; ++i) {
      positions[static_cast<size_t>(axis) * count + i] = state_.next_rope_position + i;
    }
  }
  const auto &ws = context_->language_workspaces;
  OMNI_RETURN_VAL_IF(
      !ws.tokens->CopyFromHost(input_tokens.data(), static_cast<size_t>(count) * sizeof(int32_t)) ||
          !ws.positions->CopyDataFromVector(positions),
      SetError("failed to upload Alpamayo verify inputs"));
  predictions->resize(static_cast<size_t>(count));
  auto &plan = context_->verify_plans[static_cast<size_t>(count)];
  OMNI_RETURN_VAL_IF(
      !plan->Run(static_cast<size_t>(count) * sizeof(int32_t), predictions->data(), elapsed_ms),
      SetError("Alpamayo resident verify graph execution failed"));
  return true;
}

bool AlpamayoExecutor::CommitVerifyStep(const int32_t accepted_step_count,
                                        const int32_t next_token) {
  OMNI_RETURN_VAL_IF(accepted_step_count <= 0 || accepted_step_count > state_.last_verify_count,
                     SetError("invalid Alpamayo verify commit count"));
  for (int32_t i = 0;
       i < accepted_step_count && i < static_cast<int32_t>(state_.pending_verify_tokens.size());
       ++i) {
    state_.cached_tokens.push_back(state_.pending_verify_tokens[static_cast<size_t>(i)]);
  }
  if (context_->dflash2 != nullptr && context_->language_workspaces.tapped_hidden != nullptr) {
    OMNI_RETURN_VAL_IF(
        !context_->dflash2->AppendContext(context_->language_workspaces.tapped_hidden->view(),
                                          accepted_step_count),
        SetError(context_->dflash2->error_message()));
  }
  state_.pending_token_id = next_token;
  state_.used_token_count += accepted_step_count;
  state_.next_rope_position += accepted_step_count;
  const int32_t next_pos[3] = {state_.next_rope_position, state_.next_rope_position,
                               state_.next_rope_position};
  OMNI_RETURN_VAL_IF(
      !context_->language_workspaces.positions->CopyFromHost(next_pos, sizeof(next_pos)) ||
          !state_.decode_cache_position->CopyFromHost(&state_.used_token_count,
                                                      sizeof(state_.used_token_count)) ||
          !context_->language_workspaces.sample->CopyFromHost(&next_token, sizeof(next_token)),
      SetError("failed to commit Alpamayo speculative decode state"));
  return true;
}

bool AlpamayoExecutor::RunSpeculativeCotDecode(
    const int32_t first_token_id, const int32_t max_cot_tokens,
    const TextStreamCallback &stream_callback, std::vector<int32_t> *const generated_token_ids,
    std::string *const reasoning_text, bool *const is_anchor_reached,
    double *const decode_time_ms) {
  OMNI_RETURN_VAL_IF(generated_token_ids == nullptr || reasoning_text == nullptr ||
                         is_anchor_reached == nullptr || decode_time_ms == nullptr ||
                         context_ == nullptr || context_->dflash2 == nullptr,
                     SetError("invalid Alpamayo speculative CoT decode arguments"));
  const auto &tr = model_.data().model_config.traj_ids;
  const int32_t vocab = model_.data().model_config.text.vocabulary_size;
  const int32_t block_size = context_->dflash2->block_size();
  TextStream text_stream(stream_callback);
  *is_anchor_reached = false;
  *decode_time_ms = 0.0;
  generated_token_ids->clear();

  auto emit_token = [&](const int32_t token_id) -> bool {
    generated_token_ids->push_back(token_id);
    if (token_id == tr.future_start || token_id == tr.future_end) {
      return true;
    }
    std::string piece;
    if (model_.processor().tokenizer()->Decode({token_id}, &piece)) {
      OMNI_RETURN_VAL_IF(!text_stream.Append(piece), SetError(text_stream.error_message()));
    }
    return true;
  };

  auto unmask_verify_row = [&](const int32_t row_idx, int32_t *const token_id) -> bool {
    if (!IsMaskedTrajectoryToken(*token_id)) {
      return true;
    }
    const size_t elem = RuntimeElementSize();
    const size_t row_bytes = static_cast<size_t>(vocab) * elem;
    const memory::BufferPtr row_view = memory::Buffer::CreateDeviceBufferView(
        context_->language_workspaces.logits, static_cast<size_t>(row_idx) * row_bytes, row_bytes);
    OMNI_RETURN_VAL_IF(row_view == nullptr, SetError("failed to slice verify logits row"));
    std::vector<float> logits(static_cast<size_t>(vocab), 0.0F);
    if (RuntimeScalarType() == backend::ScalarType::kFloat32) {
      OMNI_RETURN_VAL_IF(!row_view->CopyToHost(row_bytes, logits.data()), false);
    } else {
      std::vector<uint16_t> raw(static_cast<size_t>(vocab));
      OMNI_RETURN_VAL_IF(!row_view->CopyToHost(row_bytes, raw.data()), false);
      for (int32_t i = 0; i < vocab; ++i) {
        logits[static_cast<size_t>(i)] =
            RuntimeScalarType() == backend::ScalarType::kBFloat16
                ? BFloat16BitsToFloat(raw[static_cast<size_t>(i)])
                : HalfBitsToFloat(raw[static_cast<size_t>(i)]);
      }
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int32_t eos_id = model_.data().model_config.text.eos_token_id;
    if (eos_id >= 0 && eos_id < vocab && eos_id != tr.future_start) {
      logits[static_cast<size_t>(eos_id)] = neg_inf;
    }
    for (int32_t id = tr.history_id0; id < std::min(vocab, tr.history_id0 + tr.history_vocab_size);
         ++id) {
      logits[static_cast<size_t>(id)] = neg_inf;
    }
    for (int32_t id = tr.future_id0; id < std::min(vocab, tr.future_id0 + tr.future_vocab_size);
         ++id) {
      logits[static_cast<size_t>(id)] = neg_inf;
    }
    GreedySampler greedy;
    return greedy.Sample(logits.data(), static_cast<size_t>(vocab), token_id);
  };

  int32_t anchor = first_token_id;
  if (anchor == tr.future_start) {
    generated_token_ids->push_back(anchor);
    *is_anchor_reached = true;
    int32_t ignored_next = -1;
    double step_ms = 0.0;
    OMNI_RETURN_VAL_IF(!RunDecodeStep(&ignored_next, &step_ms), false);
    *decode_time_ms += step_ms;
    OMNI_RETURN_VAL_IF(!text_stream.Finish(), SetError(text_stream.error_message()));
    *reasoning_text = text_stream.text();
    return true;
  }

  OMNI_RETURN_VAL_IF(!emit_token(anchor), false);
  while (static_cast<int32_t>(generated_token_ids->size()) < max_cot_tokens &&
         !text_stream.is_cancelled()) {
    const int32_t remaining = max_cot_tokens - static_cast<int32_t>(generated_token_ids->size());
    const int32_t capacity_left = state_.cache_capacity - state_.used_token_count - 2;
    const int32_t max_draft = std::min({block_size - 1, remaining, capacity_left - 1});
    if (max_draft < 1) {
      int32_t next_token = -1;
      double step_ms = 0.0;
      OMNI_RETURN_VAL_IF(!RunDecodeStep(&next_token, &step_ms), false);
      *decode_time_ms += step_ms;
      OMNI_RETURN_VAL_IF(!unmask_verify_row(0, &next_token), false);
      if (next_token != state_.pending_token_id) {
        state_.pending_token_id = next_token;
        OMNI_RETURN_VAL_IF(
            !context_->language_workspaces.sample->CopyFromHost(&next_token, sizeof(next_token)),
            false);
      }
      anchor = next_token;
      OMNI_RETURN_VAL_IF(!emit_token(anchor), false);
      if (anchor == tr.future_start) {
        *is_anchor_reached = true;
        int32_t ignored_next = -1;
        OMNI_RETURN_VAL_IF(!RunDecodeStep(&ignored_next, &step_ms), false);
        *decode_time_ms += step_ms;
        break;
      }
      continue;
    }

    std::vector<int32_t> draft_tokens;
    double draft_ms = 0.0;
    OMNI_RETURN_VAL_IF(!context_->dflash2->Propose(anchor, max_draft, &draft_tokens, &draft_ms),
                       SetError(context_->dflash2->error_message()));
    *decode_time_ms += draft_ms;

    // Mask out forbidden trajectory tokens from draft proposals before target verification.
    std::vector<int32_t> verify_inputs;
    verify_inputs.reserve(1U + draft_tokens.size());
    verify_inputs.push_back(anchor);
    for (const int32_t dt : draft_tokens) {
      if (IsMaskedTrajectoryToken(dt)) {
        break;
      }
      verify_inputs.push_back(dt);
      if (dt == tr.future_start) {
        break;
      }
    }
    if (verify_inputs.size() < 2U) {
      int32_t next_token = -1;
      double step_ms = 0.0;
      OMNI_RETURN_VAL_IF(!RunDecodeStep(&next_token, &step_ms), false);
      *decode_time_ms += step_ms;
      OMNI_RETURN_VAL_IF(!unmask_verify_row(0, &next_token), false);
      if (next_token != state_.pending_token_id) {
        state_.pending_token_id = next_token;
        OMNI_RETURN_VAL_IF(
            !context_->language_workspaces.sample->CopyFromHost(&next_token, sizeof(next_token)),
            false);
      }
      anchor = next_token;
      OMNI_RETURN_VAL_IF(!emit_token(anchor), false);
      if (anchor == tr.future_start) {
        *is_anchor_reached = true;
        int32_t ignored_next = -1;
        OMNI_RETURN_VAL_IF(!RunDecodeStep(&ignored_next, &step_ms), false);
        *decode_time_ms += step_ms;
        break;
      }
      continue;
    }

    std::vector<int32_t> target_preds;
    double verify_ms = 0.0;
    OMNI_RETURN_VAL_IF(!RunVerifyStep(verify_inputs, &target_preds, &verify_ms), false);
    *decode_time_ms += verify_ms;

    const int32_t num_drafts = static_cast<int32_t>(verify_inputs.size()) - 1;
    int32_t accepted_drafts = 0;
    int32_t bonus_token = target_preds[0];
    OMNI_RETURN_VAL_IF(!unmask_verify_row(0, &bonus_token), false);
    bool is_hit_anchor_in_drafts = false;
    while (accepted_drafts < num_drafts) {
      if (bonus_token != verify_inputs[static_cast<size_t>(accepted_drafts + 1)]) {
        break;
      }
      ++accepted_drafts;
      if (verify_inputs[static_cast<size_t>(accepted_drafts)] == tr.future_start) {
        is_hit_anchor_in_drafts = true;
        break;
      }
      bonus_token = target_preds[static_cast<size_t>(accepted_drafts)];
      OMNI_RETURN_VAL_IF(!unmask_verify_row(accepted_drafts, &bonus_token), false);
    }

    if (is_hit_anchor_in_drafts) {
      // Anchor was included in verify_inputs[accepted_drafts], so committing
      // (accepted_drafts + 1) slots commits the anchor's K/V directly into the KV cache!
      for (int32_t i = 1; i <= accepted_drafts; ++i) {
        OMNI_RETURN_VAL_IF(!emit_token(verify_inputs[static_cast<size_t>(i)]), false);
      }
      OMNI_RETURN_VAL_IF(!CommitVerifyStep(accepted_drafts + 1, tr.future_start), false);
      *is_anchor_reached = true;
      break;
    }

    // Emit accepted drafts + bonus token; commit (accepted_drafts + 1) input slots.
    for (int32_t i = 1; i <= accepted_drafts; ++i) {
      OMNI_RETURN_VAL_IF(!emit_token(verify_inputs[static_cast<size_t>(i)]), false);
    }
    OMNI_RETURN_VAL_IF(!CommitVerifyStep(accepted_drafts + 1, bonus_token), false);
    anchor = bonus_token;
    if (static_cast<int32_t>(generated_token_ids->size()) < max_cot_tokens) {
      OMNI_RETURN_VAL_IF(!emit_token(anchor), false);
    }
    if (anchor == tr.future_start) {
      *is_anchor_reached = true;
      int32_t ignored_next = -1;
      double anchor_ms = 0.0;
      OMNI_RETURN_VAL_IF(!RunDecodeStep(&ignored_next, &anchor_ms), false);
      *decode_time_ms += anchor_ms;
      break;
    }
  }

  OMNI_RETURN_VAL_IF(!text_stream.Finish(), SetError(text_stream.error_message()));
  *reasoning_text = text_stream.text();
  return true;
}

bool AlpamayoExecutor::CopyCandidateSuffixToSharedCache(const int32_t candidate_index,
                                                        const int32_t prompt_length,
                                                        const int32_t suffix_length) {
  if (suffix_length <= 0) {
    return true;
  }
  const auto &t = model_.data().model_config.text;
  const auto &bw = context_->batched_cot_workspaces;
  OMNI_RETURN_VAL_IF(candidate_index < 0 || candidate_index >= bw.allocated_batch ||
                         suffix_length > bw.max_suffix_tokens ||
                         prompt_length + suffix_length > state_.cache_capacity,
                     SetError("invalid candidate suffix KV copy bounds"));
  const size_t elem = RuntimeElementSize();
  const size_t kv_row_bytes = static_cast<size_t>(t.key_value_head_count) * t.head_size * elem;
  const size_t copy_bytes = static_cast<size_t>(suffix_length) * kv_row_bytes;
  const size_t prefix_layer_bytes = static_cast<size_t>(state_.cache_capacity) * kv_row_bytes;
  const size_t suffix_batch_bytes = static_cast<size_t>(bw.max_suffix_tokens) * kv_row_bytes;
  const size_t suffix_layer_bytes = static_cast<size_t>(bw.allocated_batch) * suffix_batch_bytes;

  for (int32_t layer = 0; layer < t.layer_count; ++layer) {
    const size_t src_off = static_cast<size_t>(layer) * suffix_layer_bytes +
                           static_cast<size_t>(candidate_index) * suffix_batch_bytes;
    const size_t dst_off = static_cast<size_t>(layer) * prefix_layer_bytes +
                           static_cast<size_t>(prompt_length) * kv_row_bytes;
    const memory::BufferPtr src_k =
        memory::Buffer::CreateDeviceBufferView(bw.suffix_key_cache, src_off, copy_bytes);
    const memory::BufferPtr dst_k =
        memory::Buffer::CreateDeviceBufferView(state_.key_cache, dst_off, copy_bytes);
    const memory::BufferPtr src_v =
        memory::Buffer::CreateDeviceBufferView(bw.suffix_value_cache, src_off, copy_bytes);
    const memory::BufferPtr dst_v =
        memory::Buffer::CreateDeviceBufferView(state_.value_cache, dst_off, copy_bytes);
    OMNI_RETURN_VAL_IF(src_k == nullptr || dst_k == nullptr || src_v == nullptr ||
                           dst_v == nullptr || !dst_k->CopyFromBuffer(*src_k) ||
                           !dst_v->CopyFromBuffer(*src_v),
                       SetError("failed to copy candidate suffix KV into shared cache"));
  }
  return true;
}

bool AlpamayoExecutor::RunBatchedCotDecode(
    const AlpamayoTrajectoryRequest &request, const int32_t num_samples,
    const int32_t prompt_used_tokens, const int32_t prompt_rope_pos,
    const int32_t prefill_first_token_id, const std::vector<float> &prompt_end_logits,
    std::vector<std::vector<int32_t>> *const all_generated_ids,
    std::vector<std::string> *const all_reasoning_texts,
    std::vector<int32_t> *const all_suffix_lengths, std::vector<bool> *const all_anchor_reached,
    double *const total_decode_ms) {
  OMNI_RETURN_VAL_IF(all_generated_ids == nullptr || all_reasoning_texts == nullptr ||
                         all_suffix_lengths == nullptr || all_anchor_reached == nullptr ||
                         total_decode_ms == nullptr || num_samples <= 1 ||
                         num_samples > kMaxBatchedSamples,
                     SetError("invalid Alpamayo batched CoT decode arguments"));
  const auto &tr = model_.data().model_config.traj_ids;
  const int32_t vocab = model_.data().model_config.text.vocabulary_size;
  const int32_t max_cot = request.max_cot_tokens > 0 ? request.max_cot_tokens : 256;
  const int32_t max_suffix = max_cot + 2;
  OMNI_RETURN_VAL_IF(!EnsureBatchedCotWorkspaces(num_samples, max_suffix), false);

  backend::ExecutionPlan *batched_plan = nullptr;
  OMNI_RETURN_VAL_IF(!GetOrBuildBatchedCotPlan(num_samples, &batched_plan), false);

  // Sample initial CoT token for each of the K candidates from the shared prompt-end logits.
  const bool is_stochastic = request.temperature > 0.0F;
  const bool has_masked_first = is_stochastic || IsMaskedTrajectoryToken(prefill_first_token_id);
  std::vector<float> masked_first_logits;
  if (has_masked_first) {
    masked_first_logits = prompt_end_logits;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int32_t eos_id = model_.data().model_config.text.eos_token_id;
    if (eos_id >= 0 && eos_id < vocab && eos_id != tr.future_start) {
      masked_first_logits[static_cast<size_t>(eos_id)] = neg_inf;
    }
    for (int32_t id = tr.history_id0; id < std::min(vocab, tr.history_id0 + tr.history_vocab_size);
         ++id) {
      masked_first_logits[static_cast<size_t>(id)] = neg_inf;
    }
    for (int32_t id = tr.future_id0; id < std::min(vocab, tr.future_id0 + tr.future_vocab_size);
         ++id) {
      masked_first_logits[static_cast<size_t>(id)] = neg_inf;
    }
  }

  TokenSampler sampler;
  SamplingConfig sampling_cfg;
  sampling_cfg.temperature = request.temperature;
  sampling_cfg.top_p = request.top_p;
  sampling_cfg.top_k = request.top_k;
  sampling_cfg.presence_penalty = 0.0F;
  const std::vector<uint8_t> empty_presence(static_cast<size_t>(vocab), 0U);

  std::vector<int32_t> current_tokens(static_cast<size_t>(num_samples), prefill_first_token_id);
  if (has_masked_first) {
    for (int32_t b = 0; b < num_samples; ++b) {
      int32_t chosen = -1;
      if (is_stochastic) {
        std::mt19937_64 rng(request.seed + static_cast<uint64_t>(b));
        OMNI_RETURN_VAL_IF(!sampler.Sample(masked_first_logits.data(), static_cast<size_t>(vocab),
                                           sampling_cfg, empty_presence, &rng, &chosen),
                           SetError("failed to sample initial batched CoT token"));
      } else {
        GreedySampler greedy;
        OMNI_RETURN_VAL_IF(!greedy.Sample(masked_first_logits.data(), static_cast<size_t>(vocab),
                                          &chosen),
                           SetError("failed to argmax initial batched CoT token"));
      }
      current_tokens[static_cast<size_t>(b)] = chosen;
    }
  }

  // Initialize device-side batched positions, prefix_length, suffix_step=0, and GPU sampler params.
  std::vector<int32_t> batched_positions(static_cast<size_t>(num_samples) * 3U, prompt_rope_pos);
  const int32_t init_step = 0;
  const float params_host[2] = {request.temperature, request.top_p};
  const uint64_t seed_host = request.seed;
  const auto &bw = context_->batched_cot_workspaces;
  OMNI_RETURN_VAL_IF(
      !bw.tokens->CopyDataFromVector(current_tokens) ||
          !bw.positions->CopyDataFromVector(batched_positions) ||
          !bw.prefix_length->CopyFromHost(&prompt_used_tokens, sizeof(prompt_used_tokens)) ||
          !bw.suffix_step->CopyFromHost(&init_step, sizeof(init_step)) ||
          !bw.sampling_params->CopyFromHost(params_host, sizeof(params_host)) ||
          !bw.seed_buffer->CopyFromHost(&seed_host, sizeof(seed_host)),
      SetError("failed to initialize Alpamayo batched CoT state"));

  all_generated_ids->assign(static_cast<size_t>(num_samples), {});
  all_reasoning_texts->assign(static_cast<size_t>(num_samples), "");
  all_suffix_lengths->assign(static_cast<size_t>(num_samples), 0);
  all_anchor_reached->assign(static_cast<size_t>(num_samples), false);
  std::vector<bool> is_committed_done(static_cast<size_t>(num_samples), false);
  std::vector<std::unique_ptr<TextStream>> streams;
  streams.reserve(static_cast<size_t>(num_samples));
  for (int32_t b = 0; b < num_samples; ++b) {
    streams.push_back(std::make_unique<TextStream>(b == 0 ? request.stream_callback
                                                          : TextStreamCallback{}));
  }

  *total_decode_ms = 0.0;
  std::vector<int32_t> next_tokens(static_cast<size_t>(num_samples), 0);
  for (int32_t step = 0; step < max_cot; ++step) {
    bool is_any_active = false;
    for (int32_t b = 0; b < num_samples; ++b) {
      if (is_committed_done[static_cast<size_t>(b)]) {
        continue;
      }
      is_any_active = true;
      const int32_t tok = current_tokens[static_cast<size_t>(b)];
      (*all_generated_ids)[static_cast<size_t>(b)].push_back(tok);
      if (tok == tr.future_start) {
        (*all_anchor_reached)[static_cast<size_t>(b)] = true;
      } else if (tok != tr.future_end) {
        std::string piece;
        if (model_.processor().tokenizer()->Decode({tok}, &piece)) {
          OMNI_RETURN_VAL_IF(!streams[static_cast<size_t>(b)]->Append(piece),
                             SetError(streams[static_cast<size_t>(b)]->error_message()));
        }
      }
    }
    if (!is_any_active) {
      break;
    }

    // One batched GPU forward commits current_tokens[0..K-1] into suffix_kv[b][step] and
    // produces GPU-sampled next_tokens[0..K-1] (only K * 4 bytes transferred D2H!).
    double step_ms = 0.0;
    OMNI_RETURN_VAL_IF(!batched_plan->Run(static_cast<size_t>(num_samples) * sizeof(int32_t),
                                          next_tokens.data(), &step_ms),
                       SetError("Alpamayo batched CoT decode plan failed"));
    *total_decode_ms += step_ms;

    bool is_all_done = true;
    for (int32_t b = 0; b < num_samples; ++b) {
      if (!is_committed_done[static_cast<size_t>(b)]) {
        (*all_suffix_lengths)[static_cast<size_t>(b)] = step + 1;
        if ((*all_anchor_reached)[static_cast<size_t>(b)]) {
          is_committed_done[static_cast<size_t>(b)] = true;
        }
      }
      if (!is_committed_done[static_cast<size_t>(b)]) {
        is_all_done = false;
      }
    }
    if (is_all_done || streams[0]->is_cancelled()) {
      break;
    }
    current_tokens = next_tokens;
  }

  for (int32_t b = 0; b < num_samples; ++b) {
    OMNI_RETURN_VAL_IF(!streams[static_cast<size_t>(b)]->Finish(),
                       SetError(streams[static_cast<size_t>(b)]->error_message()));
    (*all_reasoning_texts)[static_cast<size_t>(b)] = streams[static_cast<size_t>(b)]->text();
  }
  return true;
}

bool AlpamayoExecutor::ReadLogitsAsFloat(std::vector<float> *const logits_f32) const {
  OMNI_RETURN_VAL_IF(logits_f32 == nullptr || context_ == nullptr, false);
  const int32_t vocab = model_.data().model_config.text.vocabulary_size;
  const backend::ScalarType type = RuntimeScalarType();
  logits_f32->resize(static_cast<size_t>(vocab));
  if (type == backend::ScalarType::kFloat32) {
    return context_->language_workspaces.logits->CopyToHost(
        static_cast<size_t>(vocab) * sizeof(float), logits_f32->data());
  }
  std::vector<uint16_t> raw(static_cast<size_t>(vocab));
  OMNI_RETURN_VAL_IF(!context_->language_workspaces.logits->CopyToHost(
                         raw.size() * sizeof(uint16_t), raw.data()),
                     false);
  if (type == backend::ScalarType::kBFloat16) {
    for (int32_t i = 0; i < vocab; ++i) {
      (*logits_f32)[static_cast<size_t>(i)] = BFloat16BitsToFloat(raw[static_cast<size_t>(i)]);
    }
  } else {
    for (int32_t i = 0; i < vocab; ++i) {
      (*logits_f32)[static_cast<size_t>(i)] = HalfBitsToFloat(raw[static_cast<size_t>(i)]);
    }
  }
  return true;
}

bool AlpamayoExecutor::IsMaskedTrajectoryToken(const int32_t token_id) const {
  const auto &tr = model_.data().model_config.traj_ids;
  const int32_t eos_id = model_.data().model_config.text.eos_token_id;
  if (token_id == eos_id && eos_id != tr.future_start) {
    return true;
  }
  if (token_id >= tr.history_id0 && token_id < tr.history_id0 + tr.history_vocab_size) {
    return true;
  }
  if (token_id >= tr.future_id0 && token_id < tr.future_id0 + tr.future_vocab_size) {
    return true;
  }
  return false;
}

bool AlpamayoExecutor::RunExpertDiffusion(const int32_t prefix_length,
                                          const int32_t rope_start_position,
                                          const int32_t diffusion_steps,
                                          const float diffusion_temperature, const uint64_t seed,
                                          const bool is_deterministic_noise,
                                          std::vector<float> *const sampled_actions,
                                          double *const elapsed_ms) {
  OMNI_RETURN_VAL_IF(sampled_actions == nullptr || elapsed_ms == nullptr || context_ == nullptr,
                     SetError("invalid Alpamayo expert diffusion outputs"));
  const auto &e = model_.data().model_config.expert;
  const auto &a = model_.data().model_config.action_space;
  OMNI_RETURN_VAL_IF(!e.is_enabled, SetError("Alpamayo checkpoint has no action expert"));
  const int32_t steps = diffusion_steps > 0 ? diffusion_steps : e.num_inference_steps;
  OMNI_RETURN_VAL_IF(steps <= 0 || prefix_length + a.num_waypoints > state_.cache_capacity,
                     SetError("Alpamayo expert diffusion exceeds KV cache capacity"));

  // Prepare 3D M-RoPE positions for the 64 expert tokens starting right after the VLM prefix.
  const int32_t n_tokens = a.num_waypoints;
  std::vector<int32_t> expert_positions(static_cast<size_t>(n_tokens) * 3U);
  for (int32_t axis = 0; axis < 3; ++axis) {
    for (int32_t i = 0; i < n_tokens; ++i) {
      expert_positions[static_cast<size_t>(axis) * n_tokens + i] = rope_start_position + i;
    }
  }
  OMNI_RETURN_VAL_IF(
      !context_->expert_workspaces.positions->CopyDataFromVector(expert_positions),
      SetError("failed to upload Alpamayo expert positions"));

  // Initialize action noise x_0 ~ N(0, I) * diffusion_temperature.
  const size_t action_count = static_cast<size_t>(n_tokens) * a.action_dim;
  std::vector<float> init_noise(action_count, 0.0F);
  if (!is_deterministic_noise) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (size_t i = 0U; i < action_count; ++i) {
      init_noise[i] = normal(rng) * diffusion_temperature;
    }
  }

  const backend::ScalarType type = RuntimeScalarType();
  if (type == backend::ScalarType::kFloat32) {
    OMNI_RETURN_VAL_IF(!context_->expert_workspaces.action->CopyFromHost(
                           init_noise.data(), action_count * sizeof(float)),
                       SetError("failed to upload expert initial noise"));
  } else {
    std::vector<uint16_t> encoded(action_count);
    for (size_t i = 0U; i < action_count; ++i) {
      encoded[i] = type == backend::ScalarType::kBFloat16 ? FloatToBFloat16Bits(init_noise[i])
                                                          : FloatToHalfBits(init_noise[i]);
    }
    OMNI_RETURN_VAL_IF(!context_->expert_workspaces.action->CopyFromHost(
                           encoded.data(), action_count * sizeof(uint16_t)),
                       SetError("failed to upload expert initial noise"));
  }

  // Upload dynamic prefix_length to device memory so one resident CUDA Graph per step count
  // serves all CoT prefix lengths with zero graph re-capture across candidates and scenes.
  OMNI_RETURN_VAL_IF(!context_->expert_workspaces.cache_position->CopyFromHost(
                         &prefix_length, sizeof(prefix_length)),
                     SetError("failed to upload Alpamayo expert prefix position"));

  const size_t action_bytes = action_count * RuntimeElementSize();
  backend::ExecutionPlan *expert_plan = nullptr;
  const auto existing_plan = context_->expert_plans.find(steps);
  if (existing_plan != context_->expert_plans.end()) {
    expert_plan = existing_plan->second.get();
  } else {
    const float dt = 1.0F / static_cast<float>(steps);
    const OperatorIterationBinder bind_layer =
        [this](const std::string &variable, const int32_t layer,
               OperatorGraphBindings *const iteration) {
          return BindExpertLayer(variable, layer, iteration);
        };
    std::vector<backend::ComputeNode> all_step_nodes;
    for (int32_t step = 0; step < steps; ++step) {
      const float t_start = static_cast<float>(step) / static_cast<float>(steps);
      OperatorGraphBindings bindings;
      OMNI_RETURN_VAL_IF(!BuildExpertBindings(t_start, dt, &bindings), false);
      OMNI_RETURN_VAL_IF(!graph_config_.AppendSections({"expert"}, bindings, bind_layer,
                                                       &all_step_nodes),
                         SetError(graph_config_.error_message()));
    }
    backend::Allocation readback = context_->expert_workspaces.action->allocation();
    readback.size_bytes = action_bytes;
    std::unique_ptr<backend::ExecutionPlan> compiled;
    OMNI_RETURN_VAL_IF(!model_.data().backend->CreateExecutionPlan(type, all_step_nodes, readback,
                                                                   &compiled),
                       SetError("failed to compile Alpamayo expert diffusion execution plan"));
    expert_plan = compiled.get();
    context_->expert_plans.emplace(steps, std::move(compiled));
  }
  OMNI_RETURN_VAL_IF(expert_plan == nullptr, SetError("Alpamayo expert execution plan is null"));

  sampled_actions->resize(action_count);
  if (type == backend::ScalarType::kFloat32) {
    OMNI_RETURN_VAL_IF(!expert_plan->Run(action_bytes, sampled_actions->data(), elapsed_ms),
                       SetError("Alpamayo expert diffusion plan failed"));
  } else {
    std::vector<uint16_t> raw(action_count);
    OMNI_RETURN_VAL_IF(!expert_plan->Run(action_bytes, raw.data(), elapsed_ms),
                       SetError("Alpamayo expert diffusion plan failed"));
    for (size_t i = 0U; i < action_count; ++i) {
      (*sampled_actions)[i] = type == backend::ScalarType::kBFloat16 ? BFloat16BitsToFloat(raw[i])
                                                                     : HalfBitsToFloat(raw[i]);
    }
  }
  return true;
}

bool AlpamayoExecutor::PredictTrajectory(const AlpamayoTrajectoryRequest &request,
                                         AlpamayoTrajectoryResult *const result) {
  ClearError();
  OMNI_RETURN_VAL_IF(result == nullptr, SetError("trajectory result output is null"));
  std::vector<AlpamayoTrajectoryResult> batch;
  OMNI_RETURN_VAL_IF(!PredictTrajectoryMultiSample(request, 1, &batch) || batch.empty(), false);
  *result = std::move(batch.front());
  return true;
}

bool AlpamayoExecutor::PredictTrajectoryMultiSample(
    const AlpamayoTrajectoryRequest &request, const int32_t num_samples,
    std::vector<AlpamayoTrajectoryResult> *const results) {
  ClearError();
  OMNI_RETURN_VAL_IF(results == nullptr || num_samples <= 0,
                     SetError("invalid multi-sample trajectory outputs or sample count"));
  OMNI_RETURN_VAL_IF(context_ == nullptr || context_->decode_plan == nullptr,
                     SetError("Alpamayo executor is not initialized"));
  OMNI_RETURN_VAL_IF(request.camera_frames.empty(),
                     SetError("Alpamayo trajectory request requires at least one camera frame"));
  OMNI_RETURN_VAL_IF(request.ego_history_poses.size() < 2U,
                     SetError("Alpamayo trajectory request requires ego history poses"));

  const auto wall_start = std::chrono::steady_clock::now();
  results->clear();
  results->resize(static_cast<size_t>(num_samples));
  OMNI_RETURN_VAL_IF(!ResetState(), SetError("failed to reset Alpamayo state"));

  EncodedVisionBatch vision_batch;
  OMNI_RETURN_VAL_IF(!EncodeImages(request.camera_frames, &vision_batch), false);

  AlpamayoPreparedPrompt prompt;
  OMNI_RETURN_VAL_IF(!model_.processor().PrepareTrajectoryPrompt(
                         request, vision_batch.image_spans, state_.cache_capacity, &prompt),
                     SetError(model_.processor().error_message()));

  int32_t prefill_first_token_id = -1;
  int32_t prefill_delta = 0;
  int32_t cached_prefix = 0;
  double prefill_ms = 0.0;
  OMNI_RETURN_VAL_IF(!RunPrefill(prompt, vision_batch, false, "", &prefill_first_token_id,
                                 &prefill_delta, &cached_prefix, &prefill_ms),
                     false);

  const int32_t prompt_used_tokens = state_.used_token_count;
  const int32_t prompt_rope_pos = state_.next_rope_position;
  const auto &tr = model_.data().model_config.traj_ids;
  const int32_t vocab = model_.data().model_config.text.vocabulary_size;
  const int32_t max_cot = request.max_cot_tokens > 0 ? request.max_cot_tokens : 256;
  const bool is_stochastic = request.temperature > 0.0F;
  const bool has_masked_first = is_stochastic || IsMaskedTrajectoryToken(prefill_first_token_id);

  // Snapshot prompt-end logits once so all K candidates share the exact prefill KV cache.
  std::vector<float> prompt_end_logits;
  if (has_masked_first) {
    OMNI_RETURN_VAL_IF(!ReadLogitsAsFloat(&prompt_end_logits),
                       SetError("failed to snapshot prompt-end logits"));
  }

  const std::vector<uint8_t> empty_presence(static_cast<size_t>(vocab), 0U);
  TokenSampler sampler;
  SamplingConfig sampling_cfg;
  sampling_cfg.temperature = request.temperature;
  sampling_cfg.top_p = request.top_p;
  sampling_cfg.top_k = request.top_k;
  sampling_cfg.presence_penalty = 0.0F;
  const std::string backend_name =
      std::string("native_") + backend::BackendName(model_.data().backend->kind()) + "(omni-runtime)";

  // Fast Path 1: K > 1 Batched Shared-Prefix CoT Decode with GPU-resident Masked Top-P sampling.
  if (num_samples > 1 && num_samples <= kMaxBatchedSamples) {
    std::vector<std::vector<int32_t>> all_generated_ids;
    std::vector<std::string> all_reasoning_texts;
    std::vector<int32_t> all_suffix_lengths;
    std::vector<bool> all_anchor_reached;
    double batched_decode_ms = 0.0;
    OMNI_RETURN_VAL_IF(!RunBatchedCotDecode(request, num_samples, prompt_used_tokens,
                                            prompt_rope_pos, prefill_first_token_id,
                                            prompt_end_logits, &all_generated_ids,
                                            &all_reasoning_texts, &all_suffix_lengths,
                                            &all_anchor_reached, &batched_decode_ms),
                       false);

    const double per_sample_decode_ms = batched_decode_ms / static_cast<double>(num_samples);
    for (int32_t sample_idx = 0; sample_idx < num_samples; ++sample_idx) {
      const auto sample_start = std::chrono::steady_clock::now();
      AlpamayoTrajectoryResult &sample_out = (*results)[static_cast<size_t>(sample_idx)];
      sample_out.generated_token_ids = std::move(all_generated_ids[static_cast<size_t>(sample_idx)]);
      sample_out.reasoning_text = std::move(all_reasoning_texts[static_cast<size_t>(sample_idx)]);
      const int32_t suffix_len = all_suffix_lengths[static_cast<size_t>(sample_idx)];
      OMNI_RETURN_VAL_IF(
          !CopyCandidateSuffixToSharedCache(sample_idx, prompt_used_tokens, suffix_len), false);

      int32_t prefix_length = prompt_used_tokens + suffix_len;
      int32_t expert_rope_start = prompt_rope_pos + suffix_len;
      double extra_anchor_ms = 0.0;
      if (!all_anchor_reached[static_cast<size_t>(sample_idx)]) {
        state_.used_token_count = prefix_length;
        state_.next_rope_position = expert_rope_start;
        const int32_t anchor = tr.future_start;
        const int32_t anchor_pos[3] = {expert_rope_start, expert_rope_start, expert_rope_start};
        int32_t ignored_next = -1;
        state_.pending_token_id = anchor;
        OMNI_RETURN_VAL_IF(
            !context_->language_workspaces.positions->CopyFromHost(anchor_pos, sizeof(anchor_pos)) ||
                !state_.decode_cache_position->CopyFromHost(&state_.used_token_count,
                                                            sizeof(state_.used_token_count)) ||
                !context_->language_workspaces.sample->CopyFromHost(&anchor, sizeof(anchor)) ||
                !RunDecodeStep(&ignored_next, &extra_anchor_ms),
            SetError("failed to commit fallback <|traj_future_start|> anchor after batched CoT"));
        sample_out.generated_token_ids.push_back(anchor);
        prefix_length = state_.used_token_count;
        expert_rope_start = state_.next_rope_position;
      }

      const uint64_t sample_seed = request.seed + static_cast<uint64_t>(sample_idx);
      double expert_ms = 0.0;
      OMNI_RETURN_VAL_IF(!RunExpertDiffusion(prefix_length, expert_rope_start,
                                             request.diffusion_steps, request.diffusion_temperature,
                                             sample_seed, request.is_deterministic_noise,
                                             &sample_out.sampled_actions, &expert_ms),
                         false);

      UnicycleActionSpace::InitialState t0_state;
      OMNI_RETURN_VAL_IF(!model_.action_space().ActionToTrajectory(
                             sample_out.sampled_actions, request.ego_history_poses,
                             &sample_out.predicted_waypoints, &t0_state),
                         SetError("failed to integrate Alpamayo unicycle action space"));

      const double sample_wall_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                    (sample_idx == 0 ? wall_start : sample_start))
              .count();
      sample_out.initial_speed_mps = t0_state.speed_mps;
      sample_out.initial_course_rad = t0_state.course_rad;
      sample_out.vision_token_count = vision_batch.total_vision_tokens;
      sample_out.prefill_token_count = prefill_delta;
      sample_out.cot_token_count = static_cast<int32_t>(sample_out.generated_token_ids.size());
      sample_out.vision_time_ms = sample_idx == 0 ? vision_batch.elapsed_ms : 0.0;
      sample_out.prefill_time_ms = sample_idx == 0 ? prefill_ms : 0.0;
      sample_out.cot_decode_time_ms = per_sample_decode_ms + extra_anchor_ms;
      sample_out.expert_diffusion_time_ms = expert_ms;
      sample_out.total_time_ms = sample_wall_ms;
      sample_out.gpu_memory_bytes = context_->gpu_memory_bytes;
      sample_out.backend_name = backend_name;
    }
    return true;
  }

  auto mask_trajectory_logits = [&](std::vector<float> *const logits) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int32_t eos_id = model_.data().model_config.text.eos_token_id;
    if (eos_id >= 0 && eos_id < vocab && eos_id != tr.future_start) {
      (*logits)[static_cast<size_t>(eos_id)] = neg_inf;
    }
    for (int32_t id = tr.history_id0; id < std::min(vocab, tr.history_id0 + tr.history_vocab_size);
         ++id) {
      (*logits)[static_cast<size_t>(id)] = neg_inf;
    }
    for (int32_t id = tr.future_id0; id < std::min(vocab, tr.future_id0 + tr.future_vocab_size);
         ++id) {
      (*logits)[static_cast<size_t>(id)] = neg_inf;
    }
  };

  for (int32_t sample_idx = 0; sample_idx < num_samples; ++sample_idx) {
    const auto sample_start = std::chrono::steady_clock::now();
    AlpamayoTrajectoryResult &sample_out = (*results)[static_cast<size_t>(sample_idx)];
    const uint64_t sample_seed = request.seed + static_cast<uint64_t>(sample_idx);
    std::mt19937_64 rng(sample_seed);

    // Restore KV cursor and resident M-RoPE position to the shared prompt boundary.
    state_.used_token_count = prompt_used_tokens;
    state_.next_rope_position = prompt_rope_pos;
    if (context_->dflash2 != nullptr) {
      OMNI_RETURN_VAL_IF(!context_->dflash2->RewindTo(prompt_used_tokens),
                         SetError(context_->dflash2->error_message()));
    }
    const int32_t reset_pos[3] = {prompt_rope_pos, prompt_rope_pos, prompt_rope_pos};
    OMNI_RETURN_VAL_IF(
        !context_->language_workspaces.positions->CopyFromHost(reset_pos, sizeof(reset_pos)) ||
            !state_.decode_cache_position->CopyFromHost(&state_.used_token_count,
                                                        sizeof(state_.used_token_count)),
        SetError("failed to restore shared prompt KV position"));

    int32_t current_token = prefill_first_token_id;
    if (has_masked_first) {
      std::vector<float> logits = prompt_end_logits;
      mask_trajectory_logits(&logits);
      int32_t chosen = -1;
      if (is_stochastic) {
        OMNI_RETURN_VAL_IF(!sampler.Sample(logits.data(), static_cast<size_t>(vocab), sampling_cfg,
                                           empty_presence, &rng, &chosen),
                           SetError("failed to sample initial CoT token"));
      } else {
        GreedySampler greedy;
        OMNI_RETURN_VAL_IF(!greedy.Sample(logits.data(), static_cast<size_t>(vocab), &chosen),
                           SetError("failed to argmax initial CoT token"));
      }
      current_token = chosen;
    }
    state_.pending_token_id = current_token;
    OMNI_RETURN_VAL_IF(!context_->language_workspaces.sample->CopyFromHost(&current_token,
                                                                           sizeof(current_token)),
                       SetError("failed to upload initial CoT token"));

    const TextStreamCallback stream_cb =
        sample_idx == 0 ? request.stream_callback : TextStreamCallback{};
    bool is_anchor_reached = false;
    double decode_ms = 0.0;

    // Fast Path 2: Lossless DFlash2 speculative CoT decode for deterministic K=1 trajectories.
    if (!is_stochastic && context_->dflash2 != nullptr) {
      OMNI_RETURN_VAL_IF(!RunSpeculativeCotDecode(current_token, max_cot, stream_cb,
                                                  &sample_out.generated_token_ids,
                                                  &sample_out.reasoning_text, &is_anchor_reached,
                                                  &decode_ms),
                         false);
    } else {
      auto pick_next_unmasked = [&](int32_t *const token_id) -> bool {
        if (!is_stochastic && !IsMaskedTrajectoryToken(*token_id)) {
          return true;
        }
        std::vector<float> logits;
        OMNI_RETURN_VAL_IF(!ReadLogitsAsFloat(&logits),
                           SetError("failed to read logits for trajectory token masking"));
        mask_trajectory_logits(&logits);
        int32_t chosen = -1;
        if (is_stochastic) {
          OMNI_RETURN_VAL_IF(!sampler.Sample(logits.data(), static_cast<size_t>(vocab),
                                             sampling_cfg, empty_presence, &rng, &chosen),
                             SetError("failed to sample masked CoT token"));
        } else {
          GreedySampler greedy;
          OMNI_RETURN_VAL_IF(!greedy.Sample(logits.data(), static_cast<size_t>(vocab), &chosen),
                             SetError("failed to argmax masked CoT token"));
        }
        *token_id = chosen;
        state_.pending_token_id = chosen;
        OMNI_RETURN_VAL_IF(
            !context_->language_workspaces.sample->CopyFromHost(&chosen, sizeof(chosen)),
            SetError("failed to upload masked CoT token"));
        return true;
      };

      TextStream text_stream(stream_cb);
      for (int32_t step = 0; step < max_cot; ++step) {
        sample_out.generated_token_ids.push_back(current_token);
        if (current_token == tr.future_start) {
          is_anchor_reached = true;
          int32_t ignored_next = -1;
          double anchor_step_ms = 0.0;
          OMNI_RETURN_VAL_IF(!RunDecodeStep(&ignored_next, &anchor_step_ms), false);
          decode_ms += anchor_step_ms;
          break;
        }
        if (current_token != tr.future_end) {
          std::string decoded_piece;
          if (model_.processor().tokenizer()->Decode({current_token}, &decoded_piece)) {
            OMNI_RETURN_VAL_IF(!text_stream.Append(decoded_piece),
                               SetError(text_stream.error_message()));
            if (text_stream.is_cancelled()) {
              break;
            }
          }
        }
        if (step + 1 >= max_cot) {
          break;
        }
        int32_t next_token = -1;
        double step_ms = 0.0;
        OMNI_RETURN_VAL_IF(!RunDecodeStep(&next_token, &step_ms), false);
        decode_ms += step_ms;
        OMNI_RETURN_VAL_IF(!pick_next_unmasked(&next_token), false);
        current_token = next_token;
      }
      OMNI_RETURN_VAL_IF(!text_stream.Finish(), SetError(text_stream.error_message()));
      sample_out.reasoning_text = text_stream.text();
    }

    if (!is_anchor_reached) {
      int32_t ignored_next = -1;
      double step_ms = 0.0;
      OMNI_RETURN_VAL_IF(!RunDecodeStep(&ignored_next, &step_ms), false);
      decode_ms += step_ms;
      const int32_t anchor = tr.future_start;
      state_.pending_token_id = anchor;
      OMNI_RETURN_VAL_IF(
          !context_->language_workspaces.sample->CopyFromHost(&anchor, sizeof(anchor)) ||
              !RunDecodeStep(&ignored_next, &step_ms),
          SetError("failed to commit <|traj_future_start|> anchor into KV cache"));
      decode_ms += step_ms;
      sample_out.generated_token_ids.push_back(anchor);
    }

    const int32_t prefix_length = state_.used_token_count;
    const int32_t expert_rope_start = state_.next_rope_position;
    double expert_ms = 0.0;
    OMNI_RETURN_VAL_IF(!RunExpertDiffusion(prefix_length, expert_rope_start,
                                           request.diffusion_steps, request.diffusion_temperature,
                                           sample_seed, request.is_deterministic_noise,
                                           &sample_out.sampled_actions, &expert_ms),
                       false);

    UnicycleActionSpace::InitialState t0_state;
    OMNI_RETURN_VAL_IF(!model_.action_space().ActionToTrajectory(
                           sample_out.sampled_actions, request.ego_history_poses,
                           &sample_out.predicted_waypoints, &t0_state),
                       SetError("failed to integrate Alpamayo unicycle action space"));

    const double sample_wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                  (sample_idx == 0 ? wall_start : sample_start))
            .count();
    sample_out.initial_speed_mps = t0_state.speed_mps;
    sample_out.initial_course_rad = t0_state.course_rad;
    sample_out.vision_token_count = vision_batch.total_vision_tokens;
    sample_out.prefill_token_count = prefill_delta;
    sample_out.cot_token_count = static_cast<int32_t>(sample_out.generated_token_ids.size());
    sample_out.vision_time_ms = sample_idx == 0 ? vision_batch.elapsed_ms : 0.0;
    sample_out.prefill_time_ms = sample_idx == 0 ? prefill_ms : 0.0;
    sample_out.cot_decode_time_ms = decode_ms;
    sample_out.expert_diffusion_time_ms = expert_ms;
    sample_out.total_time_ms = sample_wall_ms;
    sample_out.gpu_memory_bytes = context_->gpu_memory_bytes;
    sample_out.backend_name = backend_name;
  }
  return true;
}

bool AlpamayoExecutor::Execute(const ModelRequest &request, ModelResult *const result) {
  OMNI_RETURN_VAL_IF(result == nullptr, SetError("model result is null"));
  if (const auto *const generation = std::get_if<GenerationRequest>(&request)) {
    auto *const output = std::get_if<GenerationResult>(result);
    OMNI_RETURN_VAL_IF(output == nullptr, SetError("GenerationRequest requires GenerationResult"));
    return ExecuteGeneration(*generation, output);
  }
  if (const auto *const logits_req = std::get_if<LogitsEvalRequest>(&request)) {
    auto *const output = std::get_if<LogitsEvalResult>(result);
    OMNI_RETURN_VAL_IF(output == nullptr, SetError("LogitsEvalRequest requires LogitsEvalResult"));
    return ExecuteLogitsEval(*logits_req, output);
  }
  const auto &action_req = std::get<ActionRequest>(request);
  auto *const action_out = std::get_if<ActionResult>(result);
  OMNI_RETURN_VAL_IF(action_out == nullptr, SetError("ActionRequest requires ActionResult"));
  return ExecuteActionRequest(action_req, action_out);
}

bool AlpamayoExecutor::ExecuteGeneration(const GenerationRequest &request,
                                         GenerationResult *const output) {
  ClearError();
  OMNI_RETURN_VAL_IF(context_ == nullptr || context_->decode_plan == nullptr,
                     SetError("Alpamayo executor is not initialized"));
  if (!request.enable_prefix_cache) {
    OMNI_RETURN_VAL_IF(!ResetState(), SetError("failed to reset Alpamayo generation state"));
  }

  EncodedVisionBatch vision_batch;
  if (!request.image_path.empty()) {
    AlpamayoCameraFrame frame;
    frame.camera_id = 1;
    frame.image_path = request.image_path;
    OMNI_RETURN_VAL_IF(!EncodeImages({frame}, &vision_batch), false);
    output->input_image_size = vision_batch.first_input_size;
    output->resized_image_size = vision_batch.first_resized_size;
    output->vision_token_count = vision_batch.total_vision_tokens;
    output->vision_time_ms = vision_batch.elapsed_ms;
  }

  AlpamayoPreparedPrompt prompt;
  OMNI_RETURN_VAL_IF(!model_.processor().PrepareGenerationPrompt(
                         request, vision_batch.image_spans, state_.cache_capacity, &prompt),
                     SetError(model_.processor().error_message()));

  GenerationRequest effective = request;
  if (effective.auto_clamp_max_new_tokens) {
    const int32_t remaining = state_.cache_capacity - static_cast<int32_t>(prompt.tokens.size());
    OMNI_RETURN_VAL_IF(remaining <= 0, SetError("prompt exceeds context capacity"));
    effective.max_new_tokens = std::min(effective.max_new_tokens, remaining);
  }
  OMNI_RETURN_VAL_IF(
      static_cast<int32_t>(prompt.tokens.size()) + effective.max_new_tokens > state_.cache_capacity,
      SetError("prompt and max_new_tokens exceed Alpamayo context capacity"));

  int32_t first_token_id = -1;
  int32_t prefill_delta = 0;
  int32_t cached_prefix = 0;
  double prefill_ms = 0.0;
  OMNI_RETURN_VAL_IF(!RunPrefill(prompt, vision_batch, request.enable_prefix_cache,
                                 request.image_path, &first_token_id, &prefill_delta,
                                 &cached_prefix, &prefill_ms),
                     false);

  output->backend_name = std::string("native_") +
                         backend::BackendName(model_.data().backend->kind()) + "(omni-runtime)";
  output->prompt_token_ids = prompt.tokens;
  output->prefill_token_count = prefill_delta;
  output->cached_prefix_token_count = cached_prefix;
  output->prefill_time_ms = prefill_ms;
  output->gpu_memory_bytes = context_->gpu_memory_bytes;

  const auto &t = model_.data().model_config.text;
  const AutoregressiveRunner::DecodeStep decode_step = [this](int32_t *const token,
                                                              double *const elapsed_ms) {
    return RunDecodeStep(token, elapsed_ms);
  };
  std::string runner_error;
  const bool is_speculative = effective.is_speculative_enabled && effective.temperature <= 0.0F &&
                              effective.presence_penalty == 0.0F && context_->dflash2 != nullptr;
  if (is_speculative) {
    const AutoregressiveRunner::DraftStep draft_step =
        [this](const int32_t anchor_token, const int32_t max_draft_tokens,
               std::vector<int32_t> *const drafts, double *const elapsed_ms) {
          OMNI_RETURN_VAL_IF(
              !context_->dflash2->Propose(anchor_token, max_draft_tokens, drafts, elapsed_ms),
              SetError(context_->dflash2->error_message()));
          return true;
        };
    const AutoregressiveRunner::VerifyStep verify_step =
        [this](const std::vector<int32_t> &input_tokens, std::vector<int32_t> *const predictions,
               double *const elapsed_ms) {
          return RunVerifyStep(input_tokens, predictions, elapsed_ms);
        };
    const AutoregressiveRunner::CommitStep commit_step =
        [this](const int32_t accepted_step_count, const int32_t next_token) {
          return CommitVerifyStep(accepted_step_count, next_token);
        };
    OMNI_RETURN_VAL_IF(
        !AutoregressiveRunner::RunSpeculativeWithDrafter(
            effective, first_token_id, t.vocabulary_size, t.eos_token_id, t.eos_token_id,
            *model_.processor().tokenizer(), decode_step, draft_step, verify_step, commit_step,
            output, &runner_error),
        SetError(error_message().empty() ? runner_error : error_message()));
  } else {
    OMNI_RETURN_VAL_IF(!AutoregressiveRunner::Run(effective, first_token_id, t.vocabulary_size,
                                                  t.eos_token_id, t.eos_token_id,
                                                  *model_.processor().tokenizer(), decode_step,
                                                  output, &runner_error),
                       SetError(error_message().empty() ? runner_error : error_message()));
  }
  output->gpu_memory_bytes = context_->gpu_memory_bytes;
  return true;
}

bool AlpamayoExecutor::ExecuteLogitsEval(const LogitsEvalRequest &request,
                                         LogitsEvalResult *const output) {
  ClearError();
  OMNI_RETURN_VAL_IF(output == nullptr || context_ == nullptr ||
                         model_.processor().tokenizer() == nullptr,
                     SetError("Alpamayo logits evaluation is not initialized"));
  std::vector<int32_t> tokens = request.token_ids;
  if (tokens.empty()) {
    OMNI_RETURN_VAL_IF(!model_.processor().tokenizer()->Encode(request.text, &tokens),
                       SetError(model_.processor().tokenizer()->error_message()));
  }
  const auto &t = model_.data().model_config.text;
  const std::string backend_name =
      std::string("native_") + backend::BackendName(model_.data().backend->kind()) + "(omni-runtime)";
  if (request.is_tokenize_only) {
    *output = LogitsEvalResult{};
    output->token_ids = std::move(tokens);
    output->vocabulary_size = t.vocabulary_size;
    output->backend_name = backend_name;
    return true;
  }
  const int32_t total_tokens = static_cast<int32_t>(tokens.size());
  OMNI_RETURN_VAL_IF(total_tokens < 2 || request.eval_start_index < 0 ||
                         request.eval_start_index >= total_tokens - 1,
                     SetError("invalid logits evaluation range"));
  OMNI_RETURN_VAL_IF(total_tokens > state_.cache_capacity,
                     SetError("logits evaluation window exceeds cache capacity"));
  OMNI_RETURN_VAL_IF(!ResetState(), SetError("failed to reset Alpamayo state"));

  *output = LogitsEvalResult{};
  output->token_ids = tokens;
  output->vocabulary_size = t.vocabulary_size;
  output->backend_name = backend_name;

  std::vector<float> logits_host;
  auto score_current = [&](const int32_t pos) -> bool {
    OMNI_RETURN_VAL_IF(!ReadLogitsAsFloat(&logits_host),
                       SetError("failed to read Alpamayo logits buffer"));
    const int32_t target = tokens[static_cast<size_t>(pos + 1)];
    double nll = 0.0;
    int32_t argmax_id = -1;
    OMNI_RETURN_VAL_IF(!ScoreLogitsRow(logits_host.data(), t.vocabulary_size, target, &nll,
                                       &argmax_id),
                       SetError("failed to score Alpamayo logits row"));
    output->total_nll += nll;
    ++output->evaluated_token_count;
    if (argmax_id == target) {
      ++output->top1_hit_count;
    }
    if (request.logits_callback &&
        !request.logits_callback(pos, target, logits_host.data(), t.vocabulary_size)) {
      output->is_cancelled = true;
    }
    return true;
  };

  // Prefill tokens[0 .. eval_start_index], then score remaining positions via cached decode graph.
  const int32_t prefix_len = request.eval_start_index + 1;
  AlpamayoPreparedPrompt prompt;
  prompt.tokens.assign(tokens.begin(), tokens.begin() + prefix_len);
  prompt.positions.resize(static_cast<size_t>(prefix_len) * 3U);
  for (int32_t axis = 0; axis < 3; ++axis) {
    for (int32_t i = 0; i < prefix_len; ++i) {
      prompt.positions[static_cast<size_t>(axis) * prefix_len + i] = i;
    }
  }
  prompt.next_rope_position = prefix_len;
  EncodedVisionBatch empty_vision;
  int32_t ignored_token = -1;
  int32_t ignored_delta = 0;
  int32_t ignored_prefix = 0;
  double step_ms = 0.0;
  OMNI_RETURN_VAL_IF(!RunPrefill(prompt, empty_vision, false, "", &ignored_token, &ignored_delta,
                                 &ignored_prefix, &step_ms),
                     false);
  output->eval_time_ms += step_ms;
  OMNI_RETURN_VAL_IF(!score_current(request.eval_start_index), false);
  if (output->is_cancelled) {
    return true;
  }

  for (int32_t pos = request.eval_start_index + 1; pos <= total_tokens - 2; ++pos) {
    const int32_t input_token = tokens[static_cast<size_t>(pos)];
    OMNI_RETURN_VAL_IF(
        !context_->language_workspaces.sample->CopyFromHost(&input_token, sizeof(input_token)) ||
            !RunDecodeStep(&ignored_token, &step_ms),
        SetError("failed during Alpamayo logits decode step"));
    output->eval_time_ms += step_ms;
    OMNI_RETURN_VAL_IF(!score_current(pos), false);
    if (output->is_cancelled) {
      return true;
    }
  }
  return true;
}

bool AlpamayoExecutor::ExecuteActionRequest(const ActionRequest &request,
                                            ActionResult *const output) {
  ClearError();
  OMNI_RETURN_VAL_IF(output == nullptr, SetError("action result is null"));
  const auto &a = model_.data().model_config.action_space;
  OMNI_RETURN_VAL_IF(request.horizon != a.num_waypoints,
                     SetError("Alpamayo action horizon must match model num_waypoints"));
  AlpamayoTrajectoryRequest traj_req;
  traj_req.navigation_text = "Keep going straight";
  // Reconstruct 20 history poses from request.state (3 floats/pose) or stationary default.
  const int32_t history_steps = (model_.data().model_config.traj_ids.tokens_per_history_traj / 3) + 1;
  traj_req.ego_history_poses.resize(static_cast<size_t>(history_steps));
  for (int32_t i = 0; i < history_steps; ++i) {
    if (static_cast<size_t>(i * 3 + 2) < request.state.size()) {
      traj_req.ego_history_poses[static_cast<size_t>(i)].xyz_m = {
          request.state[static_cast<size_t>(i * 3)],
          request.state[static_cast<size_t>(i * 3 + 1)],
          request.state[static_cast<size_t>(i * 3 + 2)],
      };
    } else {
      const float t_sec = -0.1F * static_cast<float>(history_steps - 1 - i);
      traj_req.ego_history_poses[static_cast<size_t>(i)].xyz_m = {t_sec * 5.0F, 0.0F, 0.0F};
    }
  }
  for (size_t i = 0U; i < request.observations.size(); ++i) {
    const auto &obs = request.observations[i];
    OMNI_RETURN_VAL_IF(obs == nullptr || obs->shape().size() != 3U || obs->shape()[2] != 3U,
                       SetError("Alpamayo action observations must be [H, W, 3] uint8 tensors"));
    AlpamayoCameraFrame frame;
    frame.camera_id = 1;
    frame.height_pixels = static_cast<int32_t>(obs->shape()[0]);
    frame.width_pixels = static_cast<int32_t>(obs->shape()[1]);
    frame.rgb_pixels.resize(obs->size_bytes());
    OMNI_RETURN_VAL_IF(!obs->buffer()->CopyToHost(obs->size_bytes(), frame.rgb_pixels.data()),
                       SetError("failed to copy observation image tensor"));
    traj_req.camera_frames.push_back(std::move(frame));
  }
  AlpamayoTrajectoryResult traj_res;
  OMNI_RETURN_VAL_IF(!PredictTrajectory(traj_req, &traj_res), false);
  output->horizon = a.num_waypoints;
  output->action_size = 3;
  output->actions.resize(static_cast<size_t>(a.num_waypoints) * 3U);
  for (int32_t i = 0; i < a.num_waypoints; ++i) {
    output->actions[static_cast<size_t>(i) * 3U] = traj_res.predicted_waypoints[i].xyz_m[0];
    output->actions[static_cast<size_t>(i) * 3U + 1U] = traj_res.predicted_waypoints[i].xyz_m[1];
    output->actions[static_cast<size_t>(i) * 3U + 2U] = traj_res.predicted_waypoints[i].xyz_m[2];
  }
  return true;
}

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime

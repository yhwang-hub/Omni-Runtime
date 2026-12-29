#include "Omni-Runtime/models/pi05/processor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.h"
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

std::string CleanTaskPrompt(const std::string &raw_prompt) {
  size_t begin = 0U;
  while (begin < raw_prompt.size() &&
         (raw_prompt[begin] == ' ' || raw_prompt[begin] == '\t' || raw_prompt[begin] == '\n' ||
          raw_prompt[begin] == '\r')) {
    ++begin;
  }
  size_t end = raw_prompt.size();
  while (end > begin && (raw_prompt[end - 1U] == ' ' || raw_prompt[end - 1U] == '\t' ||
                         raw_prompt[end - 1U] == '\n' || raw_prompt[end - 1U] == '\r')) {
    --end;
  }
  std::string cleaned = raw_prompt.substr(begin, end - begin);
  for (char &ch : cleaned) {
    if (ch == '_' || ch == '\n') {
      ch = ' ';
    }
  }
  return cleaned;
}

// Matches numpy.digitize(value, np.linspace(-1, 1, 257)[:-1]) - 1 exactly.
int32_t DiscretizeStateValue(const float value) {
  constexpr int32_t kNumBins = 256;
  static const std::vector<float> kBins = []() {
    std::vector<float> edges(kNumBins);
    for (int32_t i = 0; i < kNumBins; ++i) {
      edges[static_cast<size_t>(i)] = -1.0F + 2.0F * static_cast<float>(i) / 256.0F;
    }
    return edges;
  }();
  const auto it = std::upper_bound(kBins.begin(), kBins.end(), value);
  return static_cast<int32_t>(it - kBins.begin()) - 1;
}

} // namespace

Pi05Processor::Pi05Processor(const Pi05ModelConfig &config, const Tokenizer *const tokenizer,
                             const int32_t bos_token_id, const bool add_bos_token)
    : config_(config),
      tokenizer_(tokenizer),
      bos_token_id_(bos_token_id),
      add_bos_token_(add_bos_token) {
}

bool Pi05Processor::Prepare(const Pi05ActionRequest &request, PreparedInputs *const outputs,
                            std::string *const error_message) const {
  OMNI_RETURN_VAL_IF(outputs == nullptr, SetError("prepared outputs is null", error_message));
  OMNI_RETURN_VAL_IF(tokenizer_ == nullptr, SetError("Pi0.5 tokenizer is null", error_message));

  outputs->batched_rgb_pixels.clear();
  outputs->active_camera_count = 0;
  outputs->text_tokens.clear();
  outputs->formatted_prompt.clear();

  const int32_t target_size = config_.vision.image_size_pixels;
  const size_t frame_bytes =
      static_cast<size_t>(target_size) * static_cast<size_t>(target_size) * 3U;

  for (const Pi05CameraInput &camera : request.cameras) {
    if (!camera.is_active) {
      continue;
    }
    std::vector<uint8_t> loaded_pixels;
    const std::vector<uint8_t> *source_pixels = &camera.rgb_pixels;
    int32_t src_w = camera.width_pixels;
    int32_t src_h = camera.height_pixels;
    if (source_pixels->empty()) {
      OMNI_RETURN_VAL_IF(camera.image_path.empty(),
                         SetError("Active Pi0.5 camera has neither pixels nor image_path",
                                  error_message));
      OMNI_RETURN_VAL_IF(
          !ImagePreprocessor::LoadImage(camera.image_path, &loaded_pixels, &src_w, &src_h),
          SetError("Failed to decode Pi0.5 camera image: " + camera.image_path, error_message));
      source_pixels = &loaded_pixels;
    }
    const size_t expected_src_bytes =
        static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3U;
    OMNI_RETURN_VAL_IF(src_w <= 0 || src_h <= 0 || source_pixels->size() != expected_src_bytes,
                       SetError("Invalid Pi0.5 camera RGB dimensions", error_message));

    std::vector<uint8_t> resized;
    OMNI_RETURN_VAL_IF(!ResizeWithPadRgb(*source_pixels, src_w, src_h, &resized, error_message),
                       false);
    OMNI_RETURN_VAL_IF(resized.size() != frame_bytes,
                       SetError("Unexpected resized Pi0.5 frame size", error_message));
    outputs->batched_rgb_pixels.insert(outputs->batched_rgb_pixels.end(), resized.begin(),
                                       resized.end());
    ++outputs->active_camera_count;
  }

  OMNI_RETURN_VAL_IF(outputs->active_camera_count <= 0,
                     SetError("Pi0.5 requires at least one active camera image", error_message));

  std::vector<float> normalized_state;
  if (request.enable_state_normalization) {
    OMNI_RETURN_VAL_IF(!NormalizeState(request.state, &normalized_state, error_message), false);
  } else {
    normalized_state = request.state;
  }

  OMNI_RETURN_VAL_IF(
      !FormatPrompt(request.prompt, normalized_state, &outputs->formatted_prompt, error_message),
      false);

  std::vector<int32_t> encoded;
  OMNI_RETURN_VAL_IF(!tokenizer_->Encode(outputs->formatted_prompt, &encoded),
                     SetError("Failed to tokenize Pi0.5 prompt: " + tokenizer_->error_message(),
                              error_message));

  if (add_bos_token_ && bos_token_id_ >= 0 &&
      (encoded.empty() || encoded.front() != bos_token_id_)) {
    encoded.insert(encoded.begin(), bos_token_id_);
  }
  if (static_cast<int32_t>(encoded.size()) > config_.tokenizer_max_length) {
    encoded.resize(static_cast<size_t>(config_.tokenizer_max_length));
  }
  OMNI_RETURN_VAL_IF(encoded.empty(),
                     SetError("Pi0.5 tokenized prompt is empty", error_message));

  outputs->text_tokens = std::move(encoded);
  return true;
}

bool Pi05Processor::NormalizeState(const std::vector<float> &raw_state,
                                   std::vector<float> *const normalized,
                                   std::string *const error_message) const {
  OMNI_RETURN_VAL_IF(normalized == nullptr, SetError("normalized state is null", error_message));
  normalized->assign(raw_state.size(), 0.0F);
  const Pi05NormStats &stats = config_.norm_stats;
  const float eps = stats.epsilon;

  for (size_t i = 0U; i < raw_state.size(); ++i) {
    const float value = raw_state[i];
    if (stats.state_mode == PiNormMode::kMeanStd && i < stats.state_mean.size() &&
        i < stats.state_std.size()) {
      (*normalized)[i] = (value - stats.state_mean[i]) / (stats.state_std[i] + eps);
    } else if (stats.state_mode == PiNormMode::kQuantiles && i < stats.state_q01.size() &&
               i < stats.state_q99.size()) {
      const float span = stats.state_q99[i] - stats.state_q01[i] + eps;
      (*normalized)[i] = 2.0F * (value - stats.state_q01[i]) / span - 1.0F;
    } else {
      (*normalized)[i] = value;
    }
  }
  return true;
}

bool Pi05Processor::FormatPrompt(const std::string &raw_prompt,
                                 const std::vector<float> &normalized_state,
                                 std::string *const formatted_prompt,
                                 std::string *const error_message) const {
  OMNI_RETURN_VAL_IF(formatted_prompt == nullptr,
                     SetError("formatted prompt output is null", error_message));
  const std::string cleaned = CleanTaskPrompt(raw_prompt);
  if (!config_.is_state_in_prompt) {
    *formatted_prompt = cleaned;
    return true;
  }

  std::vector<float> padded(static_cast<size_t>(config_.max_state_dim), 0.0F);
  const size_t copy_count = std::min(normalized_state.size(), padded.size());
  for (size_t i = 0U; i < copy_count; ++i) {
    padded[i] = normalized_state[i];
  }

  std::ostringstream oss;
  oss << "Task: " << cleaned << ", State: ";
  for (size_t i = 0U; i < padded.size(); ++i) {
    if (i > 0U) {
      oss << ' ';
    }
    oss << DiscretizeStateValue(padded[i]);
  }
  oss << ";\nAction: ";
  *formatted_prompt = oss.str();
  return true;
}

bool Pi05Processor::UnnormalizeActions(const std::vector<float> &raw_full_actions,
                                       const bool enable_unnormalization,
                                       std::vector<float> *const full_actions,
                                       std::vector<float> *const effective_actions,
                                       std::string *const error_message) const {
  OMNI_RETURN_VAL_IF(full_actions == nullptr || effective_actions == nullptr,
                     SetError("action output pointer is null", error_message));
  const int32_t horizon = config_.action_horizon;
  const int32_t full_dim = config_.action_dim;
  const int32_t eff_dim = std::min(config_.action_effective_dim, full_dim);
  const size_t expected_size = static_cast<size_t>(horizon) * static_cast<size_t>(full_dim);
  OMNI_RETURN_VAL_IF(raw_full_actions.size() != expected_size,
                     SetError("Raw Pi0.5 action buffer size mismatch", error_message));

  *full_actions = raw_full_actions;
  effective_actions->resize(static_cast<size_t>(horizon) * static_cast<size_t>(eff_dim));
  const Pi05NormStats &stats = config_.norm_stats;
  const float eps = stats.epsilon;

  for (int32_t t = 0; t < horizon; ++t) {
    const size_t full_row = static_cast<size_t>(t) * static_cast<size_t>(full_dim);
    const size_t eff_row = static_cast<size_t>(t) * static_cast<size_t>(eff_dim);
    for (int32_t d = 0; d < eff_dim; ++d) {
      const size_t idx = static_cast<size_t>(d);
      float value = (*full_actions)[full_row + idx];
      if (enable_unnormalization) {
        if (stats.action_mode == PiNormMode::kMeanStd && idx < stats.action_mean.size() &&
            idx < stats.action_std.size()) {
          value = value * (stats.action_std[idx] + eps) + stats.action_mean[idx];
        } else if (stats.action_mode == PiNormMode::kQuantiles && idx < stats.action_q01.size() &&
                   idx < stats.action_q99.size()) {
          const float span = stats.action_q99[idx] - stats.action_q01[idx] + eps;
          value = 0.5F * (value + 1.0F) * span + stats.action_q01[idx];
        }
      }
      (*full_actions)[full_row + idx] = value;
      (*effective_actions)[eff_row + idx] = value;
    }
  }
  return true;
}

bool Pi05Processor::ResizeWithPadRgb(const std::vector<uint8_t> &source_pixels,
                                     const int32_t source_width_pixels,
                                     const int32_t source_height_pixels,
                                     std::vector<uint8_t> *const target_pixels,
                                     std::string *const error_message) const {
  OMNI_RETURN_VAL_IF(target_pixels == nullptr,
                     SetError("target pixel output is null", error_message));
  const int32_t target_size = config_.vision.image_size_pixels;
  if (source_width_pixels == target_size && source_height_pixels == target_size) {
    *target_pixels = source_pixels;
    return true;
  }
  if (source_width_pixels == source_height_pixels) {
    OMNI_RETURN_VAL_IF(
        !ImagePreprocessor::ResizeRgbBilinear(source_pixels, source_width_pixels,
                                              source_height_pixels, target_size, target_size,
                                              target_pixels),
        SetError("Failed to resize square Pi0.5 camera image", error_message));
    return true;
  }

  const float ratio = std::max(static_cast<float>(source_width_pixels) / target_size,
                               static_cast<float>(source_height_pixels) / target_size);
  const int32_t resized_w =
      std::max(1, std::min(target_size, static_cast<int32_t>(source_width_pixels / ratio)));
  const int32_t resized_h =
      std::max(1, std::min(target_size, static_cast<int32_t>(source_height_pixels / ratio)));
  std::vector<uint8_t> scaled;
  OMNI_RETURN_VAL_IF(
      !ImagePreprocessor::ResizeRgbBilinear(source_pixels, source_width_pixels,
                                            source_height_pixels, resized_w, resized_h, &scaled),
      SetError("Failed to aspect-resize Pi0.5 camera image", error_message));

  target_pixels->assign(static_cast<size_t>(target_size) * static_cast<size_t>(target_size) * 3U,
                        0U);
  const int32_t pad_left = (target_size - resized_w) / 2;
  const int32_t pad_top = (target_size - resized_h) / 2;
  for (int32_t row = 0; row < resized_h; ++row) {
    const size_t src_off = static_cast<size_t>(row) * static_cast<size_t>(resized_w) * 3U;
    const size_t dst_off =
        (static_cast<size_t>(pad_top + row) * static_cast<size_t>(target_size) +
         static_cast<size_t>(pad_left)) *
        3U;
    std::memcpy(target_pixels->data() + dst_off, scaled.data() + src_off,
                static_cast<size_t>(resized_w) * 3U);
  }
  return true;
}

} // namespace pi05
} // namespace inference
} // namespace omni_runtime

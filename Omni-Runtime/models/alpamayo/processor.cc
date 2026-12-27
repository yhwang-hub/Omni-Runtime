#include "Omni-Runtime/models/alpamayo/processor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "Omni-Runtime/inference/tokenizer/gguf_tokenizer_loader.h"
#include "Omni-Runtime/inference/tokenizer/tokenizer_factory.h"
#include "Omni-Runtime/models/alpamayo/action_space.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {
namespace {

constexpr char kDefaultSystemPrompt[] =
    "You are a driving assistant that generates safe and accurate actions.";
constexpr char kDrivingTask[] =
    "Your task: output the chain-of-thought reasoning of the driving process, "
    "then output the future trajectory.";
constexpr char kClosedThinking[] = "<think></think>";

std::string FormatRelativeTimeLabel(const int64_t delta_us) {
  double delta_s = static_cast<double>(delta_us) / 1000000.0;
  if (std::fabs(delta_s) < 0.05) {
    delta_s = 0.0;
  }
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "<t=%.1fs>", delta_s);
  return std::string(buffer);
}

} // namespace

bool AlpamayoProcessor::Init(const util::GGUFSerializer &serializer, const AlpamayoConfig &config) {
  error_message_.clear();
  config_ = config;
  GGUFTokenizerLoader loader;
  TokenizerModel tokenizer_model;
  OMNI_RETURN_VAL_IF(!loader.Load(serializer, &tokenizer_model), SetError(loader.error_message()));
  tokenizer_ = TokenizerFactory::Create(tokenizer_model.type);
  OMNI_RETURN_VAL_IF(tokenizer_ == nullptr, SetError("failed to create Alpamayo tokenizer"));
  OMNI_RETURN_VAL_IF(!tokenizer_->Init(tokenizer_model), SetError(tokenizer_->error_message()));
  return true;
}

bool AlpamayoProcessor::SmartResize(const int32_t source_height_pixels,
                                    const int32_t source_width_pixels, const int32_t factor,
                                    const int32_t min_pixels, const int32_t max_pixels,
                                    int32_t *const resized_height_pixels,
                                    int32_t *const resized_width_pixels) {
  OMNI_RETURN_VAL_IF(resized_height_pixels == nullptr || resized_width_pixels == nullptr ||
                         source_height_pixels <= 0 || source_width_pixels <= 0 || factor <= 0 ||
                         min_pixels <= 0 || max_pixels < min_pixels,
                     false);
  int32_t height = source_height_pixels;
  int32_t width = source_width_pixels;
  if (height < factor || width < factor) {
    const double scale = std::max(static_cast<double>(factor) / height,
                                  static_cast<double>(factor) / width);
    height = static_cast<int32_t>(height * scale);
    width = static_cast<int32_t>(width * scale);
  }
  int32_t h_bar = static_cast<int32_t>(std::llround(static_cast<double>(height) / factor)) * factor;
  int32_t w_bar = static_cast<int32_t>(std::llround(static_cast<double>(width) / factor)) * factor;
  h_bar = std::max(factor, h_bar);
  w_bar = std::max(factor, w_bar);
  if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
    const double beta =
        std::sqrt((static_cast<double>(height) * width) / static_cast<double>(max_pixels));
    h_bar = std::max(factor, static_cast<int32_t>(std::floor(height / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int32_t>(std::floor(width / beta / factor)) * factor);
  } else if (static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
    h_bar = std::max(factor, static_cast<int32_t>(std::ceil(height * beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int32_t>(std::ceil(width * beta / factor)) * factor);
  }
  *resized_height_pixels = h_bar;
  *resized_width_pixels = w_bar;
  return true;
}

std::string AlpamayoProcessor::CameraDisplayName(const int32_t camera_id) {
  switch (camera_id) {
    case 0:
      return "Front left camera";
    case 1:
      return "Front camera";
    case 2:
      return "Front right camera";
    case 3:
      return "Rear left camera";
    case 5:
      return "Rear right camera";
    case 6:
      return "Front telephoto camera";
    default:
      return "Camera " + std::to_string(camera_id);
  }
}

bool AlpamayoProcessor::BuildMultimodalPositions(const std::vector<int32_t> &tokens,
                                                 const std::vector<AlpamayoImageSpan> &image_grids,
                                                 AlpamayoPreparedPrompt *const prompt) const {
  OMNI_RETURN_VAL_IF(prompt == nullptr, SetError("prepared prompt output is null"));
  const int32_t total_tokens = static_cast<int32_t>(tokens.size());
  prompt->tokens = tokens;
  prompt->positions.assign(static_cast<size_t>(total_tokens) * 3U, 0);
  prompt->image_spans.clear();

  const int32_t image_id = config_.text.image_token_id;
  int32_t current_pos = 0;
  size_t grid_cursor = 0U;
  int32_t index = 0;
  while (index < total_tokens) {
    if (tokens[static_cast<size_t>(index)] != image_id) {
      const int32_t begin = index;
      while (index < total_tokens && tokens[static_cast<size_t>(index)] != image_id) {
        const int32_t pos = current_pos + (index - begin);
        prompt->positions[static_cast<size_t>(index)] = pos;
        prompt->positions[static_cast<size_t>(total_tokens) + index] = pos;
        prompt->positions[static_cast<size_t>(2) * total_tokens + index] = pos;
        ++index;
      }
      current_pos += (index - begin);
      continue;
    }
    OMNI_RETURN_VAL_IF(grid_cursor >= image_grids.size(),
                       SetError("image token span exceeds encoded vision grids"));
    const AlpamayoImageSpan &grid = image_grids[grid_cursor];
    ++grid_cursor;
    const int32_t expected_count = grid.merged_grid_height * grid.merged_grid_width;
    OMNI_RETURN_VAL_IF(expected_count <= 0 || index + expected_count > total_tokens,
                       SetError("image token count mismatch in Alpamayo prompt"));
    AlpamayoImageSpan span = grid;
    span.token_offset = index;
    span.token_count = expected_count;
    prompt->image_spans.push_back(span);
    for (int32_t row = 0; row < grid.merged_grid_height; ++row) {
      for (int32_t col = 0; col < grid.merged_grid_width; ++col) {
        const int32_t token_idx = index + row * grid.merged_grid_width + col;
        OMNI_RETURN_VAL_IF(tokens[static_cast<size_t>(token_idx)] != image_id,
                           SetError("non-contiguous image placeholder tokens"));
        prompt->positions[static_cast<size_t>(token_idx)] = current_pos;
        prompt->positions[static_cast<size_t>(total_tokens) + token_idx] = current_pos + row;
        prompt->positions[static_cast<size_t>(2) * total_tokens + token_idx] = current_pos + col;
      }
    }
    index += expected_count;
    current_pos += std::max(grid.merged_grid_height, grid.merged_grid_width);
  }
  OMNI_RETURN_VAL_IF(grid_cursor != image_grids.size(),
                     SetError("unused vision grids remain after prompt position assignment"));
  int32_t max_pos = -1;
  for (const int32_t pos : prompt->positions) {
    if (pos > max_pos) {
      max_pos = pos;
    }
  }
  prompt->next_rope_position = max_pos + 1;
  prompt->rope_delta = prompt->next_rope_position - total_tokens;
  return true;
}

bool AlpamayoProcessor::PrepareGenerationPrompt(const GenerationRequest &request,
                                                const std::vector<AlpamayoImageSpan> &image_grids,
                                                const int32_t max_context_tokens,
                                                AlpamayoPreparedPrompt *const prompt) const {
  error_message_.clear();
  OMNI_RETURN_VAL_IF(prompt == nullptr || tokenizer_ == nullptr,
                     SetError("Alpamayo processor is not initialized"));
  std::ostringstream text;
  text << "\n";
  bool has_system = false;
  if (!request.messages.empty()) {
    for (const auto &msg : request.messages) {
      if (msg.role == "system") {
        has_system = true;
        break;
      }
    }
    if (!has_system) {
      text << "<|im_start|>system\n" << kDefaultSystemPrompt << "<|im_end|>\n";
    }
    size_t next_image = 0U;
    for (const auto &msg : request.messages) {
      text << "<|im_start|>" << msg.role << "\n";
      if (msg.has_image && next_image < image_grids.size()) {
        text << "<|vision_start|><|image_pad|><|vision_end|>\n";
        ++next_image;
      }
      text << msg.content << "<|im_end|>\n";
    }
  } else {
    text << "<|im_start|>system\n" << kDefaultSystemPrompt << "<|im_end|>\n";
    text << "<|im_start|>user\n";
    for (size_t i = 0U; i < image_grids.size(); ++i) {
      text << "<|vision_start|><|image_pad|><|vision_end|>";
    }
    if (!image_grids.empty()) {
      text << "\n";
    }
    text << request.prompt << "<|im_end|>\n";
  }
  text << "<|im_start|>assistant\n";
  if (!request.assistant_prefill.empty()) {
    text << request.assistant_prefill;
  }

  std::vector<int32_t> raw_tokens;
  OMNI_RETURN_VAL_IF(!tokenizer_->Encode(text.str(), &raw_tokens),
                     SetError(tokenizer_->error_message()));

  // Expand each single <|image_pad|> placeholder to the image's merged token count.
  std::vector<int32_t> expanded;
  expanded.reserve(raw_tokens.size() + image_grids.size() * 256U);
  size_t grid_index = 0U;
  for (const int32_t token : raw_tokens) {
    if (token == config_.text.image_token_id) {
      OMNI_RETURN_VAL_IF(grid_index >= image_grids.size(),
                         SetError("prompt contains more image placeholders than images"));
      const int32_t count = image_grids[grid_index].merged_grid_height *
                            image_grids[grid_index].merged_grid_width;
      ++grid_index;
      expanded.insert(expanded.end(), static_cast<size_t>(count), token);
    } else {
      expanded.push_back(token);
    }
  }
  OMNI_RETURN_VAL_IF(static_cast<int32_t>(expanded.size()) >= max_context_tokens,
                     SetError("Alpamayo prompt exceeds max_context_tokens"));
  return BuildMultimodalPositions(expanded, image_grids, prompt);
}

bool AlpamayoProcessor::PrepareTrajectoryPrompt(const AlpamayoTrajectoryRequest &request,
                                                const std::vector<AlpamayoImageSpan> &image_grids,
                                                const int32_t max_context_tokens,
                                                AlpamayoPreparedPrompt *const prompt) const {
  error_message_.clear();
  OMNI_RETURN_VAL_IF(prompt == nullptr || tokenizer_ == nullptr,
                     SetError("Alpamayo processor is not initialized"));
  OMNI_RETURN_VAL_IF(request.camera_frames.size() != image_grids.size(),
                     SetError("camera frame count does not match encoded vision grid count"));
  OMNI_RETURN_VAL_IF(request.ego_history_poses.size() < 2U,
                     SetError("Alpamayo trajectory prediction requires at least 2 ego poses"));

  const int64_t reference_ts_us =
      request.camera_frames.empty() ? 0 : request.camera_frames.back().timestamp_us;
  const std::string system_text =
      request.system_prompt.empty() ? std::string(kDefaultSystemPrompt) : request.system_prompt;

  std::ostringstream text;
  text << "\n<|im_start|>system\n" << system_text << "<|im_end|>\n";
  text << "<|im_start|>user\n";
  int32_t previous_camera = -1;
  for (size_t i = 0U; i < request.camera_frames.size(); ++i) {
    const auto &frame = request.camera_frames[i];
    if (config_.include_camera_ids && frame.camera_id != previous_camera) {
      text << CameraDisplayName(frame.camera_id) << ": ";
    }
    text << FormatRelativeTimeLabel(frame.timestamp_us - reference_ts_us);
    text << "<|vision_start|><|image_pad|><|vision_end|>";
    previous_camera = frame.camera_id;
  }
  text << "\n<|traj_history_start|>";
  for (int32_t i = 0; i < config_.traj_ids.tokens_per_history_traj; ++i) {
    text << "<|traj_history|>";
  }
  text << "<|traj_history_end|>\n";
  text << "Navigation input is: " << request.navigation_text << "\n";
  text << kDrivingTask << "<|im_end|>\n";
  text << "<|im_start|>assistant\n" << kClosedThinking;

  std::vector<int32_t> raw_tokens;
  OMNI_RETURN_VAL_IF(!tokenizer_->Encode(text.str(), &raw_tokens),
                     SetError(tokenizer_->error_message()));

  DeltaTrajectoryTokenizer history_tokenizer(config_.traj_ids.history_vocab_size);
  std::vector<int32_t> history_token_ids;
  OMNI_RETURN_VAL_IF(!history_tokenizer.EncodeHistory(request.ego_history_poses,
                                                      config_.traj_ids.history_id0,
                                                      &history_token_ids),
                     SetError("failed to encode ego history trajectory tokens"));
  OMNI_RETURN_VAL_IF(
      static_cast<int32_t>(history_token_ids.size()) != config_.traj_ids.tokens_per_history_traj,
      SetError("ego history pose count does not match tokens_per_history_traj"));

  std::vector<int32_t> expanded;
  expanded.reserve(raw_tokens.size() + image_grids.size() * 256U);
  size_t grid_index = 0U;
  size_t history_index = 0U;
  for (const int32_t token : raw_tokens) {
    if (token == config_.text.image_token_id) {
      OMNI_RETURN_VAL_IF(grid_index >= image_grids.size(),
                         SetError("image placeholder count exceeds camera frames"));
      const int32_t count = image_grids[grid_index].merged_grid_height *
                            image_grids[grid_index].merged_grid_width;
      ++grid_index;
      expanded.insert(expanded.end(), static_cast<size_t>(count), token);
    } else if (token == config_.traj_ids.history_pad) {
      OMNI_RETURN_VAL_IF(history_index >= history_token_ids.size(),
                         SetError("history trajectory placeholder count mismatch"));
      expanded.push_back(history_token_ids[history_index]);
      ++history_index;
    } else {
      expanded.push_back(token);
    }
  }
  OMNI_RETURN_VAL_IF(history_index != history_token_ids.size(),
                     SetError("did not replace all history trajectory tokens"));
  OMNI_RETURN_VAL_IF(static_cast<int32_t>(expanded.size()) + config_.action_space.num_waypoints >=
                         max_context_tokens,
                     SetError("Alpamayo trajectory prompt exceeds max_context_tokens"));
  return BuildMultimodalPositions(expanded, image_grids, prompt);
}

const Tokenizer *AlpamayoProcessor::tokenizer() const {
  return tokenizer_.get();
}

const std::string &AlpamayoProcessor::error_message() const {
  return error_message_;
}

bool AlpamayoProcessor::SetError(const std::string &message) const {
  error_message_ = message;
  return false;
}

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime

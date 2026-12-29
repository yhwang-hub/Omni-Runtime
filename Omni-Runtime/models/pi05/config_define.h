#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace omni_runtime {
namespace inference {
namespace pi05 {

enum class PiNormMode : uint8_t {
  kIdentity = 0U,
  kMeanStd = 1U,
  kQuantiles = 2U,
};

struct Pi05VisionConfig final {
  int32_t hidden_size = 0;
  int32_t layer_count = 0;
  int32_t feed_forward_size = 0;
  int32_t head_count = 0;
  int32_t head_size = 0;
  int32_t patch_size_pixels = 0;
  int32_t image_size_pixels = 0;
  int32_t num_positions = 0;
  int32_t projection_size = 0;
  float layer_norm_epsilon = 1.0e-6F;
};

struct Pi05TransformerConfig final {
  int32_t hidden_size = 0;
  int32_t layer_count = 0;
  int32_t feed_forward_size = 0;
  int32_t head_count = 0;
  int32_t key_value_head_count = 0;
  int32_t head_size = 0;
  float rms_norm_epsilon = 1.0e-6F;
  float rope_frequency_base = 10000.0F;
};

struct Pi05NormStats final {
  PiNormMode state_mode = PiNormMode::kIdentity;
  PiNormMode action_mode = PiNormMode::kIdentity;
  float epsilon = 1.0e-8F;
  std::vector<float> state_mean;
  std::vector<float> state_std;
  std::vector<float> state_q01;
  std::vector<float> state_q99;
  std::vector<float> action_mean;
  std::vector<float> action_std;
  std::vector<float> action_q01;
  std::vector<float> action_q99;
};

// Architecture-level specification parsed from GGUF metadata so pi05-libero, pi05-base,
// pi05-droid, pi05-aloha, and future pi-family variants share a single C++ runtime.
struct Pi05ModelConfig final {
  std::string name;
  std::string variant;
  bool use_adarms = true;
  bool is_state_in_prompt = true;
  int32_t vocabulary_size = 0;
  int32_t action_dim = 32;
  int32_t action_horizon = 50;
  int32_t n_action_steps = 10;
  int32_t max_state_dim = 32;
  int32_t state_effective_dim = 8;
  int32_t action_effective_dim = 7;
  int32_t num_inference_steps = 10;
  int32_t tokenizer_max_length = 200;
  float min_period_s = 0.004F;
  float max_period_s = 4.0F;
  Pi05VisionConfig vision;
  Pi05TransformerConfig vlm;
  Pi05TransformerConfig expert;
  Pi05NormStats norm_stats;
};

struct Pi05CameraInput final {
  std::string name;
  std::string image_path;
  std::vector<uint8_t> rgb_pixels;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  bool is_active = true;
};

struct Pi05ActionRequest final {
  std::string prompt;
  std::vector<Pi05CameraInput> cameras;
  std::vector<float> state;
  // Optional initial Gaussian noise [action_horizon * action_dim]; generated from seed when empty.
  std::vector<float> initial_noise;
  int32_t num_inference_steps = 0;
  uint64_t seed = 0U;
  bool enable_state_normalization = true;
  bool enable_action_unnormalization = true;
};

struct Pi05ActionResult final {
  // Flattened [action_horizon, action_dim] full actions (unnormalized for effective dims).
  std::vector<float> full_actions;
  // Flattened [action_horizon, action_effective_dim] ready for robot / simulator execution.
  std::vector<float> actions;
  int32_t action_horizon = 0;
  int32_t action_dim = 0;
  int32_t action_effective_dim = 0;
  int32_t active_camera_count = 0;
  int32_t prefix_token_count = 0;
  double vision_time_ms = 0.0;
  double prefill_time_ms = 0.0;
  double expert_time_ms = 0.0;
  double total_time_ms = 0.0;
  std::string formatted_prompt;
};

} // namespace pi05
} // namespace inference
} // namespace omni_runtime

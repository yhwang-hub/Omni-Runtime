#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "Omni-Runtime/backend/backend.h"
#include "Omni-Runtime/inference/common/inference_config/inference_config.h"
#include "Omni-Runtime/memory/tensor.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {

enum class AlpamayoVariant : uint8_t {
  kUnknown = 0,
  kAlpamayo2Edge = 1,
  kAlpamayo2Super = 2,
  kAlpamayo15 = 3,
};

enum class AlpamayoActivation : uint8_t {
  kRelu2 = 0,
  kSwiGlu = 1,
};

struct AlpamayoVisionConfig final {
  int32_t layer_count = 0;
  int32_t hidden_size = 0;
  int32_t feed_forward_size = 0;
  int32_t head_count = 0;
  int32_t head_size = 0;
  int32_t patch_size = 16;
  int32_t num_patches = 256;
  int32_t position_grid_size = 16;
  int32_t spatial_merge_size = 2;
  int32_t projector_hidden_size = 0;
  int32_t projection_size = 0;
  int32_t min_pixels = 163840;
  int32_t max_pixels = 196608;
  float layer_norm_epsilon = 1.0e-6F;
};

struct AlpamayoTextConfig final {
  int32_t context_length = 0;
  int32_t layer_count = 0;
  int32_t hidden_size = 0;
  int32_t feed_forward_size = 0;
  int32_t vocabulary_size = 0;
  int32_t query_head_count = 0;
  int32_t key_value_head_count = 0;
  int32_t head_size = 0;
  float rms_norm_epsilon = 1.0e-5F;
  float rope_frequency_base = 100000000.0F;
  std::vector<int32_t> mrope_sections;
  AlpamayoActivation activation = AlpamayoActivation::kRelu2;
  int32_t bos_token_id = 1;
  int32_t eos_token_id = 11;
  int32_t pad_token_id = 0;
  int32_t image_token_id = 19;
  int32_t video_token_id = 18;
  int32_t vision_start_token_id = 20;
  int32_t vision_end_token_id = 21;
};

struct AlpamayoExpertConfig final {
  bool is_enabled = true;
  bool is_non_causal_attention = true;
  int32_t layer_count = 0;
  int32_t hidden_size = 0;
  int32_t feed_forward_size = 0;
  int32_t query_head_count = 0;
  int32_t key_value_head_count = 0;
  int32_t head_size = 0;
  float rms_norm_epsilon = 1.0e-5F;
  float rope_frequency_base = 100000000.0F;
  AlpamayoActivation activation = AlpamayoActivation::kRelu2;
  int32_t action_in_hidden_size = 512;
  int32_t action_in_num_enc_layers = 2;
  int32_t action_in_num_fourier_feats = 20;
  float action_in_max_freq = 100.0F;
  int32_t num_inference_steps = 10;
};

struct AlpamayoActionSpaceConfig final {
  bool use_course_heading = true;
  int32_t num_waypoints = 64;
  int32_t action_dim = 2;
  float dt_seconds = 0.1F;
  float accel_mean_mps2 = 0.029026947F;
  float accel_std_mps2 = 0.68104267F;
  float accel_min_mps2 = -9.8F;
  float accel_max_mps2 = 9.8F;
  float curvature_mean_inv_m = 0.0002692168F;
  float curvature_std_inv_m = 0.02614828F;
  float curvature_min_inv_m = -0.33F;
  float curvature_max_inv_m = 0.33F;
  float slip_gradient_rad_per_mps2 = 0.0025F;
  float v_lambda = 1.0e-6F;
  float v_ridge = 1.0e-4F;
  float theta_lambda = 3.0e-6F;
  float theta_ridge = 1.0e-8F;
};

struct AlpamayoTrajTokenIds final {
  int32_t history_id0 = 131072;
  int32_t history_vocab_size = 1000;
  int32_t future_id0 = 132072;
  int32_t future_vocab_size = 3000;
  int32_t history_start = 135077;
  int32_t history_end = 135079;
  int32_t history_pad = 135087;
  int32_t future_start = 135084;
  int32_t future_end = 135086;
  int32_t future_pad = 135088;
  int32_t tokens_per_history_traj = 57;
  int32_t tokens_per_future_traj = 128;
};

struct AlpamayoConfig final {
  AlpamayoVariant variant = AlpamayoVariant::kAlpamayo2Edge;
  std::string variant_name = "alpamayo2_edge";
  bool include_camera_ids = true;
  AlpamayoVisionConfig vision;
  AlpamayoTextConfig text;
  AlpamayoExpertConfig expert;
  AlpamayoActionSpaceConfig action_space;
  AlpamayoTrajTokenIds traj_ids;
};

struct AlpamayoWeightName final {
  std::string name;
  std::vector<uint64_t> dimensions;
};

struct AlpamayoModelData final {
  InferenceConfig config;
  AlpamayoConfig model_config;
  std::shared_ptr<backend::Backend> backend;
  std::unordered_map<std::string, memory::TensorPtr> weights;
  size_t gpu_memory_bytes = 0U;
  bool has_weights_loaded = false;
};

// One RGB camera image observation in ego-centric multi-camera capture schedule.
struct AlpamayoCameraFrame final {
  int32_t camera_id = 1;
  int64_t timestamp_us = 0;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  // Either file path or in-memory RGB24 pixels [height * width * 3] may be provided.
  std::string image_path;
  std::vector<uint8_t> rgb_pixels;
  int32_t min_pixels = 0;
  int32_t max_pixels = 0;
};

// Ego-frame 3D pose: translation in meters and row-major 3x3 rotation matrix.
struct AlpamayoEgoPose final {
  std::array<float, 3> xyz_m = {0.0F, 0.0F, 0.0F};
  std::array<float, 9> rotation = {
      1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F,
  };
};

// Full VLA driving trajectory prediction request (multi-camera images + ego history + nav).
struct AlpamayoTrajectoryRequest final {
  std::vector<AlpamayoCameraFrame> camera_frames;
  std::vector<AlpamayoEgoPose> ego_history_poses;
  std::string navigation_text;
  std::string system_prompt;
  int32_t max_cot_tokens = 256;
  int32_t diffusion_steps = 10;
  float temperature = 0.0F;
  float top_p = 1.0F;
  int32_t top_k = 0;
  float diffusion_temperature = 1.0F;
  uint64_t seed = 42U;
  bool is_deterministic_noise = false;
  TextStreamCallback stream_callback;
};

// Full VLA driving trajectory prediction output (CoT reasoning + 64-waypoint 3D trajectory).
struct AlpamayoTrajectoryResult final {
  std::string reasoning_text;
  std::vector<int32_t> generated_token_ids;
  std::vector<AlpamayoEgoPose> predicted_waypoints;
  // Raw normalized (accel, curvature) action sequence [num_waypoints * 2].
  std::vector<float> sampled_actions;
  float initial_speed_mps = 0.0F;
  float initial_course_rad = 0.0F;
  int32_t vision_token_count = 0;
  int32_t prefill_token_count = 0;
  int32_t cot_token_count = 0;
  double vision_time_ms = 0.0;
  double prefill_time_ms = 0.0;
  double cot_decode_time_ms = 0.0;
  double expert_diffusion_time_ms = 0.0;
  double total_time_ms = 0.0;
  size_t gpu_memory_bytes = 0U;
  std::string backend_name;
};

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime

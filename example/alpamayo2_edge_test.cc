#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "Omni-Runtime/inference/engine/inference_engine.h"
#include "Omni-Runtime/models/alpamayo/config_define.h"
#include "Omni-Runtime/models/alpamayo/executor.h"
#include "Omni-Runtime/models/alpamayo/model.h"
#include "example/inference_eval.h"
#include "example/trajectory_video_writer.h"

namespace omni_runtime::inference {
namespace {

constexpr int32_t kCameraWidthPx = 512;
constexpr int32_t kCameraHeightPx = 320;
constexpr int32_t kVideoWidthPx = 640;
constexpr int32_t kVideoHeightPx = 360;
constexpr int32_t kVideoFps = 10;
constexpr float kInitialSpeedMps = 8.0F;

float CameraMountYawRad(const int32_t camera_id) {
  switch (camera_id) {
    case 0:
      return 1.05F;  // Front left (+60 deg)
    case 1:
      return 0.0F;   // Front wide
    case 2:
      return -1.05F; // Front right (-60 deg)
    case 3:
      return 2.35F;  // Rear left (+135 deg)
    case 5:
      return -2.35F; // Rear right (-135 deg)
    case 6:
      return 0.0F;   // Front telephoto
    default:
      return 0.0F;
  }
}

alpamayo::AlpamayoTrajectoryRequest BuildSixCameraDrivingScenario() {
  alpamayo::AlpamayoTrajectoryRequest request;
  request.navigation_text = "Keep going straight";
  request.max_cot_tokens = 128;
  request.diffusion_steps = 10;
  request.temperature = 0.0F;
  request.diffusion_temperature = 1.0F;
  request.seed = 42U;

  // 20 ego history poses from t = -1.9s to t = 0.0s at 0.1s intervals moving along +X at 8 m/s.
  request.ego_history_poses.resize(20U);
  for (int32_t i = 0; i < 20; ++i) {
    const float t_seconds = -0.1F * static_cast<float>(19 - i);
    request.ego_history_poses[static_cast<size_t>(i)].xyz_m = {t_seconds * kInitialSpeedMps, 0.0F,
                                                               0.0F};
  }

  // Official Alpamayo2-Edge 6-camera, 22-frame capture schedule.
  struct CameraSchedule final {
    int32_t camera_id;
    std::vector<int64_t> offsets_us;
  };
  const std::vector<CameraSchedule> schedules = {
      {0, {-1000000, -100000, 0}},
      {1, {-2000000, -1000000, -500000, -100000, 0}},
      {2, {-1000000, -100000, 0}},
      {3, {-1000000, -100000, 0}},
      {5, {-1000000, -100000, 0}},
      {6, {-2000000, -1000000, -500000, -100000, 0}},
  };
  constexpr int64_t kT0Us = 4000000;
  for (const auto &entry : schedules) {
    example::TrajectoryVideoWriter::CameraIntrinsics cam;
    cam.focal_x_px = entry.camera_id == 6 ? 780.0F : 360.0F;
    cam.focal_y_px = entry.camera_id == 6 ? 780.0F : 360.0F;
    cam.center_x_px = static_cast<float>(kCameraWidthPx) * 0.5F;
    cam.center_y_px = static_cast<float>(kCameraHeightPx) * 0.5F;
    cam.height_m = 1.55F;
    cam.yaw_rad = CameraMountYawRad(entry.camera_id);

    for (const int64_t offset_us : entry.offsets_us) {
      alpamayo::AlpamayoCameraFrame frame;
      frame.camera_id = entry.camera_id;
      frame.timestamp_us = kT0Us + offset_us;
      frame.width_pixels = kCameraWidthPx;
      frame.height_pixels = kCameraHeightPx;
      const float longitudinal_m =
          (static_cast<float>(offset_us) / 1000000.0F) * kInitialSpeedMps;
      example::TrajectoryVideoWriter::RenderRoadSceneFrame(kCameraWidthPx, kCameraHeightPx, cam,
                                                           longitudinal_m, &frame.rgb_pixels);
      request.camera_frames.push_back(std::move(frame));
    }
  }
  return request;
}

constexpr char kVideoRelativeOutputPath[] = "output/alpamayo2_edge_trajectory.avi";

std::filesystem::path ResolveVideoOutputPath() {
  const char *const workspace_dir = std::getenv("BUILD_WORKSPACE_DIRECTORY");
  if (workspace_dir != nullptr && workspace_dir[0] != '\0') {
    return std::filesystem::path(workspace_dir) / kVideoRelativeOutputPath;
  }
  const char *const undeclared_dir = std::getenv("TEST_UNDECLARED_OUTPUTS_DIR");
  if (undeclared_dir != nullptr && undeclared_dir[0] != '\0') {
    return std::filesystem::path(undeclared_dir) / kVideoRelativeOutputPath;
  }
  return std::filesystem::path(kVideoRelativeOutputPath);
}

class Alpamayo2EdgeTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    engine_ = std::make_unique<InferenceEngine>();
    ASSERT_TRUE(engine_->Init(
        InferenceEvaluator::RunfilePath("Omni-Runtime/inference/conf/alpamayo2_edge.conf")
            .string()))
        << engine_->error_message();
  }

  static void TearDownTestSuite() {
    engine_.reset();
  }

  static inline std::unique_ptr<InferenceEngine> engine_;
};

TEST_F(Alpamayo2EdgeTest, VerifiesArchitectureMetadataAndAppVqaGeneration) {
  const auto *const model = dynamic_cast<const alpamayo::AlpamayoModel *>(engine_->model());
  ASSERT_NE(model, nullptr);
  const auto &cfg = model->model_config();
  EXPECT_EQ(cfg.variant, alpamayo::AlpamayoVariant::kAlpamayo2Edge);
  EXPECT_EQ(cfg.vision.layer_count, 27);
  EXPECT_EQ(cfg.vision.hidden_size, 1152);
  EXPECT_EQ(cfg.text.layer_count, 28);
  EXPECT_EQ(cfg.text.hidden_size, 2048);
  EXPECT_EQ(cfg.text.feed_forward_size, 9216);
  EXPECT_EQ(cfg.text.vocabulary_size, 135168);
  EXPECT_EQ(cfg.expert.layer_count, 28);
  EXPECT_EQ(cfg.expert.hidden_size, 512);
  EXPECT_EQ(cfg.action_space.num_waypoints, 64);

  GenerationRequest request;
  request.prompt = "Describe this scene briefly.";
  request.image_path = InferenceEvaluator::RunfilePath("test/inference/demo.jpeg").string();
  request.max_new_tokens = 64;
  std::string streamed;
  request.stream_callback = [&streamed](const std::string &chunk) {
    streamed += chunk;
    std::cout << chunk << std::flush;
    return true;
  };
  GenerationResult result;
  ASSERT_TRUE(engine_->Generate(request, &result)) << engine_->error_message();
  std::cout << std::fixed << std::setprecision(2) << "\n[Alpamayo2-Edge VQA] vision="
            << result.vision_time_ms << " ms (" << result.vision_token_count
            << " tok), prefill=" << result.prefill_tokens_per_second()
            << " tok/s, decode=" << result.decode_tokens_per_second() << " tok/s ("
            << result.decode_token_count << " tok)\n"
            << std::flush;
  EXPECT_EQ(result.text, streamed);
  EXPECT_FALSE(result.generated_token_ids.empty());
  EXPECT_GT(result.vision_token_count, 0);
  EXPECT_TRUE(InferenceEvaluator::IsValidUtf8(result.text));
  EXPECT_NE(result.text.find("woman"), std::string::npos);
  EXPECT_NE(result.text.find("sand"), std::string::npos);
}

TEST_F(Alpamayo2EdgeTest, PredictsSixCameraTrajectoryAndWritesAnnotatedVideo) {
  auto *const executor = dynamic_cast<alpamayo::AlpamayoExecutor *>(engine_->executor());
  ASSERT_NE(executor, nullptr);

  alpamayo::AlpamayoTrajectoryRequest request = BuildSixCameraDrivingScenario();
  ASSERT_EQ(request.camera_frames.size(), 22U);
  ASSERT_EQ(request.ego_history_poses.size(), 20U);

  std::cout << "\n[Alpamayo2-Edge CoT] " << std::flush;
  request.stream_callback = [](const std::string &chunk) {
    std::cout << chunk << std::flush;
    return true;
  };

  alpamayo::AlpamayoTrajectoryResult result;
  ASSERT_TRUE(executor->PredictTrajectory(request, &result)) << executor->error_message();

  const double prefill_tps = result.prefill_time_ms > 0.0
                                 ? 1000.0 * result.prefill_token_count / result.prefill_time_ms
                                 : 0.0;
  const double decode_tps = result.cot_decode_time_ms > 0.0
                                ? 1000.0 * result.cot_token_count / result.cot_decode_time_ms
                                : 0.0;
  std::cout << std::fixed << std::setprecision(2)
            << "\n\n================ Alpamayo2-Edge VLA Benchmark ================\n"
            << "Backend          : " << result.backend_name << "\n"
            << "GPU Memory       : " << static_cast<double>(result.gpu_memory_bytes) / (1024.0 * 1024.0 * 1024.0)
            << " GiB\n"
            << "Vision (22 imgs) : " << result.vision_time_ms << " ms (" << result.vision_token_count
            << " tokens)\n"
            << "Prefill          : " << result.prefill_time_ms << " ms (" << result.prefill_token_count
            << " tokens, " << prefill_tps << " tok/s)\n"
            << "CoT Decode       : " << result.cot_decode_time_ms << " ms (" << result.cot_token_count
            << " tokens, " << decode_tps << " tok/s)\n"
            << "Expert (10 steps): " << result.expert_diffusion_time_ms << " ms\n"
            << "Total VLA Latency: " << result.total_time_ms << " ms\n"
            << "Initial Speed v0 : " << result.initial_speed_mps << " m/s\n"
            << "Final Waypoint   : x=" << result.predicted_waypoints.back().xyz_m[0]
            << " m, y=" << result.predicted_waypoints.back().xyz_m[1]
            << " m, z=" << result.predicted_waypoints.back().xyz_m[2] << " m\n"
            << "==============================================================\n"
            << std::flush;

  ASSERT_EQ(result.predicted_waypoints.size(), 64U);
  EXPECT_EQ(result.sampled_actions.size(), 128U);
  EXPECT_NEAR(result.initial_speed_mps, kInitialSpeedMps, 0.5F);
  EXPECT_GT(result.vision_token_count, 0);
  EXPECT_GT(result.cot_token_count, 0);
  for (const auto &wp : result.predicted_waypoints) {
    EXPECT_TRUE(std::isfinite(wp.xyz_m[0]));
    EXPECT_TRUE(std::isfinite(wp.xyz_m[1]));
    EXPECT_TRUE(std::isfinite(wp.xyz_m[2]));
  }
  // Forward progress over 6.4 seconds should be positive and physically plausible.
  EXPECT_GT(result.predicted_waypoints.back().xyz_m[0], 5.0F);
  EXPECT_LT(result.predicted_waypoints.back().xyz_m[0], 150.0F);

  // Render 64-frame (6.4s @ 10 FPS) trajectory-annotated driving video (front camera + BEV).
  example::TrajectoryVideoWriter::CameraIntrinsics render_cam;
  render_cam.focal_x_px = 460.0F;
  render_cam.focal_y_px = 460.0F;
  render_cam.center_x_px = static_cast<float>(kVideoWidthPx) * 0.5F;
  render_cam.center_y_px = static_cast<float>(kVideoHeightPx) * 0.5F;
  render_cam.height_m = 1.55F;
  render_cam.yaw_rad = 0.0F;

  std::vector<std::vector<uint8_t>> video_frames(result.predicted_waypoints.size());
  for (size_t step = 0U; step < result.predicted_waypoints.size(); ++step) {
    const float longitudinal_m = result.predicted_waypoints[step].xyz_m[0];
    example::TrajectoryVideoWriter::RenderRoadSceneFrame(kVideoWidthPx, kVideoHeightPx, render_cam,
                                                         longitudinal_m, &video_frames[step]);
    example::TrajectoryVideoWriter::OverlayTrajectoryAndBev(
        kVideoWidthPx, kVideoHeightPx, render_cam, request.ego_history_poses,
        result.predicted_waypoints, static_cast<int32_t>(step), &video_frames[step]);
  }

  const std::filesystem::path video_path = ResolveVideoOutputPath();
  ASSERT_TRUE(example::TrajectoryVideoWriter::WriteMjpegAvi(
      video_path.string(), kVideoWidthPx, kVideoHeightPx, kVideoFps, video_frames))
      << "Failed to write annotated trajectory video to " << video_path;

  std::error_code ec;
  const uintmax_t file_size = std::filesystem::file_size(video_path, ec);
  ASSERT_FALSE(ec);
  EXPECT_GT(file_size, 32768U);
  std::ifstream verify_stream(video_path, std::ios::binary);
  char header[12] = {};
  verify_stream.read(header, sizeof(header));
  EXPECT_EQ(std::string(header, 4), "RIFF");
  EXPECT_EQ(std::string(header + 8, 4), "AVI ");
  std::cout << "[Alpamayo2-Edge Video] Saved MJPEG trajectory-annotated video ("
            << video_frames.size() << " frames, " << kVideoWidthPx << "x" << kVideoHeightPx
            << " @ " << kVideoFps << " FPS, "
            << static_cast<double>(file_size) / (1024.0 * 1024.0) << " MiB) -> "
            << video_path.string() << "\n"
            << std::flush;
}

TEST_F(Alpamayo2EdgeTest, RejectsInvalidRequests) {
  GenerationResult result;
  GenerationRequest request;
  EXPECT_FALSE(engine_->Generate(request, &result));
  request.prompt = "Hello";
  request.max_new_tokens = 1;
  EXPECT_FALSE(engine_->Generate(request, nullptr));
  request.image_path = "/nonexistent/alpamayo_missing.jpeg";
  EXPECT_FALSE(engine_->Generate(request, &result));
}

} // namespace
} // namespace omni_runtime::inference

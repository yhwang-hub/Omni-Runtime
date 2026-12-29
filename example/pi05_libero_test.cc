#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "Omni-Runtime/inference/engine/inference_engine.h"
#include "Omni-Runtime/models/pi05/config_define.h"
#include "Omni-Runtime/models/pi05/executor.h"
#include "Omni-Runtime/models/pi05/model.h"
#include "example/trajectory_video_writer.h"

namespace omni_runtime::inference {
namespace {

constexpr int32_t kCameraWidthPx = 256;
constexpr int32_t kCameraHeightPx = 256;
constexpr int32_t kVideoWidthPx = 640;
constexpr int32_t kVideoHeightPx = 360;
constexpr int32_t kVideoFps = 10;
constexpr char kVideoRelativeOutputPath[] = "output/pi05_libero_trajectory.avi";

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

void DrawPixel(const int32_t width_px, const int32_t height_px, const int32_t x, const int32_t y,
               const std::array<uint8_t, 3> &color, std::vector<uint8_t> *const rgb) {
  if (rgb == nullptr || x < 0 || x >= width_px || y < 0 || y >= height_px) {
    return;
  }
  const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width_px) +
                      static_cast<size_t>(x)) *
                     3U;
  (*rgb)[idx] = color[0];
  (*rgb)[idx + 1U] = color[1];
  (*rgb)[idx + 2U] = color[2];
}

void DrawDisk(const int32_t width_px, const int32_t height_px, const int32_t cx, const int32_t cy,
              const int32_t radius_px, const std::array<uint8_t, 3> &color,
              std::vector<uint8_t> *const rgb) {
  const int32_t r2 = radius_px * radius_px;
  for (int32_t dy = -radius_px; dy <= radius_px; ++dy) {
    for (int32_t dx = -radius_px; dx <= radius_px; ++dx) {
      if (dx * dx + dy * dy <= r2) {
        DrawPixel(width_px, height_px, cx + dx, cy + dy, color, rgb);
      }
    }
  }
}

void DrawSegment(const int32_t width_px, const int32_t height_px, const int32_t x0,
                 const int32_t y0, const int32_t x1, const int32_t y1, const int32_t radius_px,
                 const std::array<uint8_t, 3> &color, std::vector<uint8_t> *const rgb) {
  const int32_t steps = std::max(std::abs(x1 - x0), std::abs(y1 - y0));
  if (steps == 0) {
    DrawDisk(width_px, height_px, x0, y0, radius_px, color, rgb);
    return;
  }
  for (int32_t s = 0; s <= steps; ++s) {
    const float t = static_cast<float>(s) / static_cast<float>(steps);
    const int32_t x = static_cast<int32_t>(std::lround(x0 + t * static_cast<float>(x1 - x0)));
    const int32_t y = static_cast<int32_t>(std::lround(y0 + t * static_cast<float>(y1 - y0)));
    DrawDisk(width_px, height_px, x, y, radius_px, color, rgb);
  }
}

// Renders a synthetic LIBERO tabletop manipulation scene (third-person or wrist camera).
void RenderTabletopCamera(const int32_t width_px, const int32_t height_px, const bool is_wrist,
                          const std::array<float, 3> &eef_xyz_m, const float gripper_cmd,
                          std::vector<uint8_t> *const rgb) {
  if (rgb == nullptr || width_px <= 0 || height_px <= 0) {
    return;
  }
  rgb->assign(static_cast<size_t>(width_px) * static_cast<size_t>(height_px) * 3U, 0U);
  for (int32_t py = 0; py < height_px; ++py) {
    for (int32_t px = 0; px < width_px; ++px) {
      const size_t idx = (static_cast<size_t>(py) * static_cast<size_t>(width_px) +
                          static_cast<size_t>(px)) *
                         3U;
      const float fy = static_cast<float>(py) / static_cast<float>(height_px);
      uint8_t r = 178U;
      uint8_t g = 148U;
      uint8_t b = 114U;
      if (!is_wrist && fy < 0.28F) {
        r = static_cast<uint8_t>(215.0F - 35.0F * fy);
        g = static_cast<uint8_t>(220.0F - 30.0F * fy);
        b = static_cast<uint8_t>(228.0F - 20.0F * fy);
      } else {
        const float grain = ((px / 8 + py / 8) & 1) ? 6.0F : 0.0F;
        r = static_cast<uint8_t>(165.0F + grain - 18.0F * fy);
        g = static_cast<uint8_t>(132.0F + grain - 15.0F * fy);
        b = static_cast<uint8_t>(98.0F + grain - 12.0F * fy);
      }
      (*rgb)[idx] = r;
      (*rgb)[idx + 1U] = g;
      (*rgb)[idx + 2U] = b;
    }
  }

  // Draw tabletop objects: black bowl, ceramic plate, and ramekin.
  const int32_t bowl_u = is_wrist ? width_px * 45 / 100 : width_px * 42 / 100;
  const int32_t bowl_v = is_wrist ? height_px * 55 / 100 : height_px * 60 / 100;
  const int32_t plate_u = is_wrist ? width_px * 72 / 100 : width_px * 68 / 100;
  const int32_t plate_v = is_wrist ? height_px * 50 / 100 : height_px * 58 / 100;
  DrawDisk(width_px, height_px, plate_u, plate_v, width_px / 9, {236U, 236U, 240U}, rgb);
  DrawDisk(width_px, height_px, plate_u, plate_v, width_px / 13, {218U, 222U, 228U}, rgb);
  DrawDisk(width_px, height_px, bowl_u, bowl_v, width_px / 12, {34U, 36U, 42U}, rgb);
  DrawDisk(width_px, height_px, bowl_u, bowl_v, width_px / 18, {58U, 62U, 70U}, rgb);

  // Draw simplified robotic arm / gripper indicator at current end-effector position.
  const int32_t eef_u = std::clamp(
      static_cast<int32_t>(std::lround(width_px * (0.50F + eef_xyz_m[0] * 1.4F))), 16,
      width_px - 17);
  const int32_t eef_v = std::clamp(
      static_cast<int32_t>(std::lround(height_px * (0.72F - (eef_xyz_m[2] - 0.65F) * 1.2F))), 16,
      height_px - 17);
  DrawSegment(width_px, height_px, width_px / 2, 8, eef_u, eef_v, 4, {220U, 226U, 232U}, rgb);
  const std::array<uint8_t, 3> grip_color =
      gripper_cmd > 0.0F ? std::array<uint8_t, 3>{245U, 95U, 60U}
                         : std::array<uint8_t, 3>{45U, 220U, 145U};
  DrawDisk(width_px, height_px, eef_u, eef_v, 7, grip_color, rgb);
}

void ProjectEefToImage(const std::array<float, 3> &xyz_m, const int32_t view_x0,
                       const int32_t view_y0, const int32_t view_w, const int32_t view_h,
                       int32_t *const u_out, int32_t *const v_out) {
  const float norm_x = 0.50F + xyz_m[0] * 1.4F + xyz_m[1] * 0.35F;
  const float norm_y = 0.72F - (xyz_m[2] - 0.65F) * 1.2F + xyz_m[1] * 0.25F;
  *u_out = view_x0 + std::clamp(static_cast<int32_t>(std::lround(norm_x * view_w)), 6, view_w - 7);
  *v_out = view_y0 + std::clamp(static_cast<int32_t>(std::lround(norm_y * view_h)), 6, view_h - 7);
}

// Composes one annotated video frame: left 3D tabletop view with projected trajectory points,
// top-right XY bird's-eye trajectory plot, bottom-right XZ elevation trajectory plot.
void ComposeTrajectoryVideoFrame(const std::vector<std::array<float, 3>> &eef_points_m,
                                 const std::vector<float> &gripper_cmds,
                                 const int32_t active_step, std::vector<uint8_t> *const frame_rgb) {
  frame_rgb->assign(static_cast<size_t>(kVideoWidthPx) * static_cast<size_t>(kVideoHeightPx) * 3U,
                    18U);
  const int32_t left_w = 400;
  const int32_t left_h = kVideoHeightPx;

  std::vector<uint8_t> left_view;
  const std::array<float, 3> cur_xyz = eef_points_m[static_cast<size_t>(active_step)];
  const float cur_grip = gripper_cmds[static_cast<size_t>(active_step)];
  RenderTabletopCamera(left_w, left_h, false, cur_xyz, cur_grip, &left_view);
  for (int32_t y = 0; y < left_h; ++y) {
    const size_t src_off = static_cast<size_t>(y) * static_cast<size_t>(left_w) * 3U;
    const size_t dst_off = static_cast<size_t>(y) * static_cast<size_t>(kVideoWidthPx) * 3U;
    std::copy_n(left_view.data() + src_off, static_cast<size_t>(left_w) * 3U,
                frame_rgb->data() + dst_off);
  }

  // Project and draw 50-step 3D end-effector trajectory points onto the camera view.
  for (size_t i = 1U; i < eef_points_m.size(); ++i) {
    int32_t u0 = 0;
    int32_t v0 = 0;
    int32_t u1 = 0;
    int32_t v1 = 0;
    ProjectEefToImage(eef_points_m[i - 1U], 0, 0, left_w, left_h, &u0, &v0);
    ProjectEefToImage(eef_points_m[i], 0, 0, left_w, left_h, &u1, &v1);
    const bool is_past = static_cast<int32_t>(i) <= active_step;
    const std::array<uint8_t, 3> seg_color =
        is_past ? std::array<uint8_t, 3>{80U, 185U, 255U}
                : std::array<uint8_t, 3>{30U, 240U, 165U};
    DrawSegment(kVideoWidthPx, kVideoHeightPx, u0, v0, u1, v1, 2, seg_color, frame_rgb);
  }
  for (size_t i = 0U; i < eef_points_m.size(); ++i) {
    int32_t u = 0;
    int32_t v = 0;
    ProjectEefToImage(eef_points_m[i], 0, 0, left_w, left_h, &u, &v);
    const bool is_cur = static_cast<int32_t>(i) == active_step;
    const bool is_major = (i % 5U == 0U);
    if (is_cur) {
      DrawDisk(kVideoWidthPx, kVideoHeightPx, u, v, 6, {255U, 245U, 60U}, frame_rgb);
      DrawDisk(kVideoWidthPx, kVideoHeightPx, u, v, 3, {255U, 70U, 30U}, frame_rgb);
    } else if (is_major) {
      DrawDisk(kVideoWidthPx, kVideoHeightPx, u, v, 4, {255U, 110U, 35U}, frame_rgb);
      DrawDisk(kVideoWidthPx, kVideoHeightPx, u, v, 2, {255U, 255U, 255U}, frame_rgb);
    } else {
      DrawDisk(kVideoWidthPx, kVideoHeightPx, u, v, 2, {50U, 255U, 195U}, frame_rgb);
    }
  }

  // Right-side orthogonal trajectory panels: top XY (bird's-eye), bottom XZ (side elevation).
  float min_x = eef_points_m[0][0];
  float max_x = eef_points_m[0][0];
  float min_y = eef_points_m[0][1];
  float max_y = eef_points_m[0][1];
  float min_z = eef_points_m[0][2];
  float max_z = eef_points_m[0][2];
  for (const auto &pt : eef_points_m) {
    min_x = std::min(min_x, pt[0]);
    max_x = std::max(max_x, pt[0]);
    min_y = std::min(min_y, pt[1]);
    max_y = std::max(max_y, pt[1]);
    min_z = std::min(min_z, pt[2]);
    max_z = std::max(max_z, pt[2]);
  }
  const float span_x = std::max(max_x - min_x, 0.05F);
  const float span_y = std::max(max_y - min_y, 0.05F);
  const float span_z = std::max(max_z - min_z, 0.05F);

  auto draw_panel = [&](const int32_t x0, const int32_t y0, const int32_t w, const int32_t h,
                        const bool is_xz) {
    for (int32_t y = y0; y < y0 + h; ++y) {
      for (int32_t x = x0; x < x0 + w; ++x) {
        const bool border = (x == x0 || x == x0 + w - 1 || y == y0 || y == y0 + h - 1);
        DrawPixel(kVideoWidthPx, kVideoHeightPx, x, y,
                  border ? std::array<uint8_t, 3>{110U, 130U, 160U}
                         : std::array<uint8_t, 3>{16U, 22U, 34U},
                  frame_rgb);
      }
    }
    auto map_pt = [&](const std::array<float, 3> &pt, int32_t *const pu, int32_t *const pv) {
      const float nx = (pt[0] - min_x) / span_x;
      const float ny = is_xz ? (pt[2] - min_z) / span_z : (pt[1] - min_y) / span_y;
      *pu = x0 + 16 + static_cast<int32_t>(std::lround(nx * static_cast<float>(w - 32)));
      *pv = y0 + h - 16 - static_cast<int32_t>(std::lround(ny * static_cast<float>(h - 32)));
    };
    for (size_t i = 1U; i < eef_points_m.size(); ++i) {
      int32_t u0 = 0;
      int32_t v0 = 0;
      int32_t u1 = 0;
      int32_t v1 = 0;
      map_pt(eef_points_m[i - 1U], &u0, &v0);
      map_pt(eef_points_m[i], &u1, &v1);
      DrawSegment(kVideoWidthPx, kVideoHeightPx, u0, v0, u1, v1, 1, {40U, 235U, 160U}, frame_rgb);
    }
    for (size_t i = 0U; i < eef_points_m.size(); i += 5U) {
      int32_t u = 0;
      int32_t v = 0;
      map_pt(eef_points_m[i], &u, &v);
      DrawDisk(kVideoWidthPx, kVideoHeightPx, u, v, 3, {255U, 115U, 40U}, frame_rgb);
    }
    int32_t cu = 0;
    int32_t cv = 0;
    map_pt(eef_points_m[static_cast<size_t>(active_step)], &cu, &cv);
    DrawDisk(kVideoWidthPx, kVideoHeightPx, cu, cv, 5, {255U, 245U, 60U}, frame_rgb);
  };

  draw_panel(412, 12, 216, 162, false);
  draw_panel(412, 186, 216, 162, true);
}

pi05::Pi05ActionRequest BuildLiberoRequest() {
  pi05::Pi05ActionRequest req;
  req.prompt = "pick up the black bowl between the plate and the ramekin and place it on the plate";
  // Typical LIBERO 8-DoF proprioceptive state: eef_pos(3) + axis_angle(3) + gripper_qpos(2).
  req.state = {-0.05F, 0.03F, 0.78F, 2.97F, -0.22F, -0.12F, 0.028F, -0.028F};
  req.num_inference_steps = 10;
  req.seed = 42U;
  req.enable_state_normalization = true;
  req.enable_action_unnormalization = true;

  const std::array<float, 3> init_xyz = {req.state[0], req.state[1], req.state[2]};
  pi05::Pi05CameraInput cam_agentview;
  cam_agentview.name = "observation.images.image";
  cam_agentview.width_pixels = kCameraWidthPx;
  cam_agentview.height_pixels = kCameraHeightPx;
  cam_agentview.is_active = true;
  RenderTabletopCamera(kCameraWidthPx, kCameraHeightPx, false, init_xyz, -1.0F,
                       &cam_agentview.rgb_pixels);

  pi05::Pi05CameraInput cam_wrist;
  cam_wrist.name = "observation.images.image2";
  cam_wrist.width_pixels = kCameraWidthPx;
  cam_wrist.height_pixels = kCameraHeightPx;
  cam_wrist.is_active = true;
  RenderTabletopCamera(kCameraWidthPx, kCameraHeightPx, true, init_xyz, -1.0F,
                       &cam_wrist.rgb_pixels);

  pi05::Pi05CameraInput cam_empty;
  cam_empty.name = "observation.images.empty_camera_0";
  cam_empty.is_active = false;

  req.cameras = {std::move(cam_agentview), std::move(cam_wrist), std::move(cam_empty)};
  return req;
}

TEST(Pi05LiberoInferenceTest, PredictsDeterministicActionChunkAndWritesTrajectoryVideo) {
  InferenceEngine engine;
  ASSERT_TRUE(engine.Init("Omni-Runtime/inference/conf/pi05-libero.conf"))
      << engine.error_message();
  auto *const executor = dynamic_cast<pi05::Pi05Executor *>(engine.executor());
  ASSERT_NE(executor, nullptr);

  const pi05::Pi05ActionRequest request = BuildLiberoRequest();

  // Warmup call (includes one-time CUDA Graph capture).
  pi05::Pi05ActionResult first_result;
  ASSERT_TRUE(executor->PredictAction(request, &first_result)) << executor->error_message();

  EXPECT_EQ(first_result.action_horizon, 50);
  EXPECT_EQ(first_result.action_dim, 32);
  EXPECT_EQ(first_result.action_effective_dim, 7);
  EXPECT_EQ(first_result.active_camera_count, 2);
  EXPECT_GT(first_result.prefix_token_count, 512);
  ASSERT_EQ(first_result.actions.size(), 50U * 7U);
  for (const float v : first_result.actions) {
    ASSERT_TRUE(std::isfinite(v)) << "Non-finite Pi0.5 action value";
    EXPECT_LT(std::fabs(v), 10.0F) << "Unreasonable Pi0.5 action magnitude";
  }

  // Steady-state benchmark (5 resident CUDA Graph runs) + determinism check.
  constexpr int32_t kBenchRuns = 5;
  double sum_vision_ms = 0.0;
  double sum_prefill_ms = 0.0;
  double sum_expert_ms = 0.0;
  double sum_total_ms = 0.0;
  pi05::Pi05ActionResult steady_result;
  for (int32_t run = 0; run < kBenchRuns; ++run) {
    ASSERT_TRUE(executor->PredictAction(request, &steady_result)) << executor->error_message();
    sum_vision_ms += steady_result.vision_time_ms;
    sum_prefill_ms += steady_result.prefill_time_ms;
    sum_expert_ms += steady_result.expert_time_ms;
    sum_total_ms += steady_result.total_time_ms;
  }

  float max_diff = 0.0F;
  for (size_t i = 0U; i < first_result.actions.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(first_result.actions[i] - steady_result.actions[i]));
  }
  EXPECT_LT(max_diff, 1.0e-5F) << "Deterministic same-seed Pi0.5 action drift";

  const double avg_vision_ms = sum_vision_ms / kBenchRuns;
  const double avg_prefill_ms = sum_prefill_ms / kBenchRuns;
  const double avg_expert_ms = sum_expert_ms / kBenchRuns;
  const double avg_total_ms = sum_total_ms / kBenchRuns;
  std::cout << std::fixed << std::setprecision(2)
            << "\n================ Pi0.5-LIBERO Steady-State Performance ================\n"
            << "Backend          : " << engine.compute_backend() << "\n"
            << "Active Cameras   : " << steady_result.active_camera_count
            << " | Prefix Tokens: " << steady_result.prefix_token_count << "\n"
            << "Vision (Batched) : " << avg_vision_ms << " ms\n"
            << "VLM Prefix (18L) : " << avg_prefill_ms << " ms\n"
            << "Expert (10-step) : " << avg_expert_ms << " ms\n"
            << "Total E2E Chunk  : " << avg_total_ms << " ms (" << (1000.0 / avg_total_ms)
            << " chunks/s, " << (10.0 * 1000.0 / avg_total_ms) << " env-steps/s @ replan=10)\n"
            << "Action[0] (7DoF) : [" << steady_result.actions[0] << ", "
            << steady_result.actions[1] << ", " << steady_result.actions[2] << ", "
            << steady_result.actions[3] << ", " << steady_result.actions[4] << ", "
            << steady_result.actions[5] << ", " << steady_result.actions[6] << "]\n"
            << "=======================================================================\n";

  // Integrate 50-step predicted delta end-effector actions into 3D trajectory points and write AVI.
  std::vector<std::array<float, 3>> eef_points_m;
  std::vector<float> gripper_cmds;
  eef_points_m.reserve(static_cast<size_t>(steady_result.action_horizon) + 1U);
  gripper_cmds.reserve(static_cast<size_t>(steady_result.action_horizon) + 1U);
  std::array<float, 3> pos_m = {request.state[0], request.state[1], request.state[2]};
  eef_points_m.push_back(pos_m);
  gripper_cmds.push_back(-1.0F);
  constexpr float kDeltaScaleM = 0.05F;
  for (int32_t step = 0; step < steady_result.action_horizon; ++step) {
    const size_t base = static_cast<size_t>(step) * static_cast<size_t>(steady_result.action_effective_dim);
    pos_m[0] += steady_result.actions[base + 0U] * kDeltaScaleM;
    pos_m[1] += steady_result.actions[base + 1U] * kDeltaScaleM;
    pos_m[2] += steady_result.actions[base + 2U] * kDeltaScaleM;
    eef_points_m.push_back(pos_m);
    gripper_cmds.push_back(steady_result.actions[base + 6U]);
  }

  std::vector<std::vector<uint8_t>> video_frames(eef_points_m.size());
  for (size_t step = 0U; step < eef_points_m.size(); ++step) {
    ComposeTrajectoryVideoFrame(eef_points_m, gripper_cmds, static_cast<int32_t>(step),
                                &video_frames[step]);
  }
  const std::filesystem::path video_path = ResolveVideoOutputPath();
  ASSERT_TRUE(example::TrajectoryVideoWriter::WriteMjpegAvi(
      video_path.string(), kVideoWidthPx, kVideoHeightPx, kVideoFps, video_frames));
  ASSERT_TRUE(std::filesystem::exists(video_path));
  const uint64_t file_size = std::filesystem::file_size(video_path);
  EXPECT_GT(file_size, 4096U);
  std::ifstream check_avi(video_path, std::ios::binary);
  char riff[4] = {};
  check_avi.read(riff, 4);
  EXPECT_EQ(std::string(riff, 4U), "RIFF");
  std::cout << "[Pi05-LIBERO] Trajectory video written to: " << video_path << " (" << file_size
            << " bytes, " << video_frames.size() << " frames)\n";
}

} // namespace
} // namespace omni_runtime::inference

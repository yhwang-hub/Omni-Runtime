#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "Omni-Runtime/models/alpamayo/config_define.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace example {

// Zero-dependency RIFF/AVI (Baseline YCbCr 4:2:0 Motion-JPEG) video writer and pinhole-camera
// 3D driving trajectory + Bird's-Eye-View (BEV) overlay renderer.
class TrajectoryVideoWriter final {
public:
  struct CameraIntrinsics final {
    float focal_x_px = 460.0F;
    float focal_y_px = 460.0F;
    float center_x_px = 320.0F;
    float center_y_px = 180.0F;
    float height_m = 1.55F;
    float yaw_rad = 0.0F;
  };

  static void RenderRoadSceneFrame(const int32_t width_px, const int32_t height_px,
                                   const CameraIntrinsics &camera, const float longitudinal_m,
                                   std::vector<uint8_t> *const rgb_frame) {
    if (rgb_frame == nullptr || width_px <= 0 || height_px <= 0) {
      return;
    }
    rgb_frame->assign(static_cast<size_t>(width_px) * height_px * 3U, 0U);
    const int32_t horizon_y = static_cast<int32_t>(camera.center_y_px);
    const float cos_yaw = std::cos(camera.yaw_rad);
    const float sin_yaw = std::sin(camera.yaw_rad);

    for (int32_t py = 0; py < height_px; ++py) {
      for (int32_t px = 0; px < width_px; ++px) {
        const size_t offset = (static_cast<size_t>(py) * width_px + px) * 3U;
        if (py < horizon_y) {
          // Daylight sky gradient with distant horizon haze.
          const float frac = static_cast<float>(py) / static_cast<float>(std::max(horizon_y, 1));
          (*rgb_frame)[offset] = static_cast<uint8_t>(95.0F + 90.0F * frac);
          (*rgb_frame)[offset + 1U] = static_cast<uint8_t>(145.0F + 75.0F * frac);
          (*rgb_frame)[offset + 2U] = static_cast<uint8_t>(215.0F + 30.0F * frac);
          continue;
        }
        // Intersect camera ray with ground plane z = 0 (camera at height_m).
        const float dy = static_cast<float>(py - horizon_y) + 0.5F;
        const float z_cam = camera.focal_y_px * camera.height_m / dy;
        const float x_cam = (static_cast<float>(px) - camera.center_x_px) * z_cam / camera.focal_x_px;
        // Camera frame (Z forward, X right) -> Ego ground frame (X forward, Y left).
        const float ego_x = cos_yaw * z_cam - sin_yaw * (-x_cam) + longitudinal_m;
        const float ego_y = sin_yaw * z_cam + cos_yaw * (-x_cam);
        const float dist_fade = std::clamp(1.0F - z_cam / 140.0F, 0.25F, 1.0F);

        uint8_t r = 68U;
        uint8_t g = 72U;
        uint8_t b = 76U;
        const float abs_y = std::fabs(ego_y);
        if (abs_y > 5.8F) {
          // Curb / greenery / shoulder beyond the two-lane carriageway.
          r = static_cast<uint8_t>(62.0F * dist_fade + 30.0F);
          g = static_cast<uint8_t>(105.0F * dist_fade + 30.0F);
          b = static_cast<uint8_t>(66.0F * dist_fade + 25.0F);
        } else if (abs_y > 5.4F) {
          // Solid white road edge line.
          r = static_cast<uint8_t>(225.0F * dist_fade + 20.0F);
          g = static_cast<uint8_t>(225.0F * dist_fade + 20.0F);
          b = static_cast<uint8_t>(225.0F * dist_fade + 20.0F);
        } else if (std::fabs(ego_y - 1.85F) < 0.10F || std::fabs(ego_y + 1.85F) < 0.10F) {
          // Dashed lane divider (3m dash, 5m gap).
          const float cycle = std::fmod(std::fabs(ego_x), 8.0F);
          if (cycle < 3.0F) {
            r = static_cast<uint8_t>(235.0F * dist_fade + 15.0F);
            g = static_cast<uint8_t>(210.0F * dist_fade + 15.0F);
            b = static_cast<uint8_t>(90.0F * dist_fade + 15.0F);
          } else {
            r = static_cast<uint8_t>(55.0F * dist_fade + 20.0F);
            g = static_cast<uint8_t>(58.0F * dist_fade + 20.0F);
            b = static_cast<uint8_t>(64.0F * dist_fade + 20.0F);
          }
        } else {
          // Textured asphalt surface.
          const float grain =
              (static_cast<int32_t>(std::floor(ego_x * 2.0F) + std::floor(ego_y * 2.0F)) & 1)
                  ? 4.0F
                  : 0.0F;
          r = static_cast<uint8_t>(54.0F * dist_fade + 20.0F + grain);
          g = static_cast<uint8_t>(57.0F * dist_fade + 20.0F + grain);
          b = static_cast<uint8_t>(62.0F * dist_fade + 20.0F + grain);
        }
        (*rgb_frame)[offset] = r;
        (*rgb_frame)[offset + 1U] = g;
        (*rgb_frame)[offset + 2U] = b;
      }
    }
  }

  static void OverlayTrajectoryAndBev(
      const int32_t width_px, const int32_t height_px, const CameraIntrinsics &camera,
      const std::vector<inference::alpamayo::AlpamayoEgoPose> &history_poses,
      const std::vector<inference::alpamayo::AlpamayoEgoPose> &predicted_waypoints,
      const int32_t active_step, std::vector<uint8_t> *const rgb_frame) {
    if (rgb_frame == nullptr || predicted_waypoints.empty()) {
      return;
    }

    // Current ego pose at active_step for perspective projection of remaining waypoints.
    const inference::alpamayo::AlpamayoEgoPose &ego =
        active_step > 0 && active_step <= static_cast<int32_t>(predicted_waypoints.size())
            ? predicted_waypoints[static_cast<size_t>(active_step - 1)]
            : inference::alpamayo::AlpamayoEgoPose{};
    const float ego_x = ego.xyz_m[0];
    const float ego_y = ego.xyz_m[1];
    const float ego_z = ego.xyz_m[2];
    const float cos_e = ego.rotation[0];
    const float sin_e = ego.rotation[3];

    // 1. Project future 3D waypoints onto the front camera view.
    std::vector<std::array<int32_t, 2>> projected_points;
    projected_points.reserve(predicted_waypoints.size());
    for (size_t i = static_cast<size_t>(std::max(active_step, 0)); i < predicted_waypoints.size();
         ++i) {
      const float dx = predicted_waypoints[i].xyz_m[0] - ego_x;
      const float dy = predicted_waypoints[i].xyz_m[1] - ego_y;
      const float dz = predicted_waypoints[i].xyz_m[2] - ego_z;
      // Rotate into current ego frame: R^T * d.
      const float rel_x = cos_e * dx + sin_e * dy;
      const float rel_y = -sin_e * dx + cos_e * dy;
      if (rel_x < 1.2F) {
        continue;
      }
      const float x_cam = -rel_y;
      const float y_cam = -(dz - camera.height_m);
      const float z_cam = rel_x;
      const int32_t u = static_cast<int32_t>(
          std::lround(camera.focal_x_px * (x_cam / z_cam) + camera.center_x_px));
      const int32_t v = static_cast<int32_t>(
          std::lround(camera.focal_y_px * (y_cam / z_cam) + camera.center_y_px));
      if (u >= 0 && u < width_px && v >= 0 && v < height_px) {
        projected_points.push_back({u, v});
      }
    }

    // Draw connected cyan-green trajectory line and waypoint dots on the road.
    for (size_t i = 1U; i < projected_points.size(); ++i) {
      DrawLine(width_px, height_px, projected_points[i - 1U][0], projected_points[i - 1U][1],
               projected_points[i][0], projected_points[i][1], 2, {20U, 235U, 150U}, rgb_frame);
    }
    for (size_t i = 0U; i < projected_points.size(); ++i) {
      const bool is_major = (i % 5U == 0U);
      const std::array<uint8_t, 3> color =
          is_major ? std::array<uint8_t, 3>{255U, 95U, 30U} : std::array<uint8_t, 3>{40U, 255U, 180U};
      DrawCircle(width_px, height_px, projected_points[i][0], projected_points[i][1],
                 is_major ? 5 : 3, color, rgb_frame);
      if (is_major) {
        DrawCircle(width_px, height_px, projected_points[i][0], projected_points[i][1], 2,
                   {255U, 255U, 255U}, rgb_frame);
      }
    }

    // 2. Render Bird's-Eye-View (BEV) trajectory inset in top-right corner.
    const int32_t bev_size = std::min(width_px, height_px) / 2;
    const int32_t bev_x0 = width_px - bev_size - 12;
    const int32_t bev_y0 = 12;
    if (bev_x0 <= 0 || bev_y0 + bev_size >= height_px) {
      return;
    }
    // Dark translucent background + border + metric grid.
    for (int32_t y = bev_y0; y < bev_y0 + bev_size; ++y) {
      for (int32_t x = bev_x0; x < bev_x0 + bev_size; ++x) {
        const size_t idx = (static_cast<size_t>(y) * width_px + x) * 3U;
        const bool is_border =
            (x == bev_x0 || x == bev_x0 + bev_size - 1 || y == bev_y0 || y == bev_y0 + bev_size - 1);
        if (is_border) {
          (*rgb_frame)[idx] = 220U;
          (*rgb_frame)[idx + 1U] = 220U;
          (*rgb_frame)[idx + 2U] = 220U;
        } else {
          (*rgb_frame)[idx] = static_cast<uint8_t>((*rgb_frame)[idx] / 4U + 12U);
          (*rgb_frame)[idx + 1U] = static_cast<uint8_t>((*rgb_frame)[idx + 1U] / 4U + 16U);
          (*rgb_frame)[idx + 2U] = static_cast<uint8_t>((*rgb_frame)[idx + 2U] / 4U + 24U);
        }
      }
    }

    // Auto-scale BEV window to cover history and predicted path cleanly.
    float max_range_m = 25.0F;
    for (const auto &wp : predicted_waypoints) {
      max_range_m = std::max(max_range_m, std::fabs(wp.xyz_m[0]) * 1.15F);
      max_range_m = std::max(max_range_m, std::fabs(wp.xyz_m[1]) * 2.2F);
    }
    const float px_per_m = static_cast<float>(bev_size - 24) / (max_range_m * 1.25F);
    const int32_t origin_u = bev_x0 + bev_size / 2;
    const int32_t origin_v = bev_y0 + bev_size - 28;

    auto to_bev = [&](const float wx_m, const float wy_m, int32_t *const bu, int32_t *const bv) {
      *bu = std::clamp(origin_u - static_cast<int32_t>(std::lround(wy_m * px_per_m)), bev_x0 + 2,
                       bev_x0 + bev_size - 3);
      *bv = std::clamp(origin_v - static_cast<int32_t>(std::lround(wx_m * px_per_m)), bev_y0 + 2,
                       bev_y0 + bev_size - 3);
    };

    // Ego history trail (blue).
    for (size_t i = 1U; i < history_poses.size(); ++i) {
      int32_t u0 = 0;
      int32_t v0 = 0;
      int32_t u1 = 0;
      int32_t v1 = 0;
      to_bev(history_poses[i - 1U].xyz_m[0], history_poses[i - 1U].xyz_m[1], &u0, &v0);
      to_bev(history_poses[i].xyz_m[0], history_poses[i].xyz_m[1], &u1, &v1);
      DrawLine(width_px, height_px, u0, v0, u1, v1, 1, {70U, 160U, 255U}, rgb_frame);
    }
    // Predicted 64 waypoints (green path + orange markers + highlighted active ego marker).
    for (size_t i = 1U; i < predicted_waypoints.size(); ++i) {
      int32_t u0 = 0;
      int32_t v0 = 0;
      int32_t u1 = 0;
      int32_t v1 = 0;
      to_bev(predicted_waypoints[i - 1U].xyz_m[0], predicted_waypoints[i - 1U].xyz_m[1], &u0, &v0);
      to_bev(predicted_waypoints[i].xyz_m[0], predicted_waypoints[i].xyz_m[1], &u1, &v1);
      DrawLine(width_px, height_px, u0, v0, u1, v1, 2, {30U, 240U, 140U}, rgb_frame);
    }
    for (size_t i = 0U; i < predicted_waypoints.size(); i += 4U) {
      int32_t u = 0;
      int32_t v = 0;
      to_bev(predicted_waypoints[i].xyz_m[0], predicted_waypoints[i].xyz_m[1], &u, &v);
      DrawCircle(width_px, height_px, u, v, 3, {255U, 110U, 30U}, rgb_frame);
    }
    int32_t cur_u = 0;
    int32_t cur_v = 0;
    to_bev(ego_x, ego_y, &cur_u, &cur_v);
    DrawCircle(width_px, height_px, cur_u, cur_v, 5, {255U, 255U, 60U}, rgb_frame);
  }

  static bool WriteMjpegAvi(const std::string &output_path, const int32_t width_px,
                            const int32_t height_px, const int32_t fps,
                            const std::vector<std::vector<uint8_t>> &rgb_frames) {
    OMNI_RETURN_VAL_IF(width_px <= 0 || height_px <= 0 || fps <= 0 || rgb_frames.empty(), false);
    const std::filesystem::path target(output_path);
    if (target.has_parent_path()) {
      std::error_code ec;
      std::filesystem::create_directories(target.parent_path(), ec);
    }

    std::vector<std::vector<uint8_t>> jpeg_frames(rgb_frames.size());
    uint32_t max_frame_bytes = 0U;
    uint64_t total_movi_payload = 4U;
    for (size_t i = 0U; i < rgb_frames.size(); ++i) {
      OMNI_RETURN_VAL_IF(
          !EncodeRgbToJpeg(rgb_frames[i], width_px, height_px, &jpeg_frames[i]) ||
              jpeg_frames[i].empty(),
          false);
      const uint32_t sz = static_cast<uint32_t>(jpeg_frames[i].size());
      const uint32_t padded = (sz + 1U) & ~1U;
      max_frame_bytes = std::max(max_frame_bytes, padded);
      total_movi_payload += 8U + padded;
    }

    std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
    OMNI_RETURN_VAL_IF(!out.is_open(), false);

    const uint32_t num_frames = static_cast<uint32_t>(jpeg_frames.size());
    const uint32_t us_per_frame = static_cast<uint32_t>(1000000 / fps);
    const uint32_t avih_size = 56U;
    const uint32_t strh_size = 56U;
    const uint32_t strf_size = 40U;
    const uint32_t strl_size = 4U + (8U + strh_size) + (8U + strf_size);
    const uint32_t hdrl_size = 4U + (8U + avih_size) + (8U + strl_size);
    const uint32_t movi_size = static_cast<uint32_t>(total_movi_payload);
    const uint32_t idx1_size = num_frames * 16U;
    const uint32_t riff_size = 4U + (8U + hdrl_size) + (8U + movi_size) + (8U + idx1_size);

    auto write_tag = [&out](const char tag[4]) { out.write(tag, 4); };
    auto write_u32 = [&out](const uint32_t value) {
      const uint8_t bytes[4] = {
          static_cast<uint8_t>(value & 0xFFU),
          static_cast<uint8_t>((value >> 8U) & 0xFFU),
          static_cast<uint8_t>((value >> 16U) & 0xFFU),
          static_cast<uint8_t>((value >> 24U) & 0xFFU),
      };
      out.write(reinterpret_cast<const char *>(bytes), 4);
    };
    auto write_u16 = [&out](const uint16_t value) {
      const uint8_t bytes[2] = {
          static_cast<uint8_t>(value & 0xFFU),
          static_cast<uint8_t>((value >> 8U) & 0xFFU),
      };
      out.write(reinterpret_cast<const char *>(bytes), 2);
    };

    // RIFF AVI header
    write_tag("RIFF");
    write_u32(riff_size);
    write_tag("AVI ");

    // hdrl LIST
    write_tag("LIST");
    write_u32(hdrl_size);
    write_tag("hdrl");

    // avih chunk (56 bytes)
    write_tag("avih");
    write_u32(avih_size);
    write_u32(us_per_frame);
    write_u32(max_frame_bytes * static_cast<uint32_t>(fps));
    write_u32(0U);
    write_u32(0x110U); // AVIF_HASINDEX | AVIF_ISINTERLEAVED
    write_u32(num_frames);
    write_u32(0U);
    write_u32(1U);
    write_u32(max_frame_bytes);
    write_u32(static_cast<uint32_t>(width_px));
    write_u32(static_cast<uint32_t>(height_px));
    write_u32(0U);
    write_u32(0U);
    write_u32(0U);
    write_u32(0U);

    // strl LIST
    write_tag("LIST");
    write_u32(strl_size);
    write_tag("strl");

    // strh chunk (56 bytes, Motion-JPEG codec)
    write_tag("strh");
    write_u32(strh_size);
    write_tag("vids");
    write_tag("MJPG");
    write_u32(0U);
    write_u16(0U);
    write_u16(0U);
    write_u32(0U);
    write_u32(1U);
    write_u32(static_cast<uint32_t>(fps));
    write_u32(0U);
    write_u32(num_frames);
    write_u32(max_frame_bytes);
    write_u32(0xFFFFFFFFU);
    write_u32(0U);
    write_u16(0U);
    write_u16(0U);
    write_u16(static_cast<uint16_t>(width_px));
    write_u16(static_cast<uint16_t>(height_px));

    // strf chunk (BITMAPINFOHEADER, 40 bytes, biCompression = 'MJPG')
    write_tag("strf");
    write_u32(strf_size);
    write_u32(strf_size);
    write_u32(static_cast<uint32_t>(width_px));
    write_u32(static_cast<uint32_t>(height_px));
    write_u16(1U);
    write_u16(24U);
    write_tag("MJPG");
    write_u32(static_cast<uint32_t>(width_px) * static_cast<uint32_t>(height_px) * 3U);
    write_u32(0U);
    write_u32(0U);
    write_u32(0U);
    write_u32(0U);

    // movi LIST with compressed JPEG 00dc frames
    write_tag("LIST");
    write_u32(movi_size);
    write_tag("movi");
    std::vector<uint32_t> offsets(num_frames, 0U);
    uint32_t chunk_offset = 4U;
    for (uint32_t i = 0U; i < num_frames; ++i) {
      const auto &jpeg = jpeg_frames[i];
      const uint32_t sz = static_cast<uint32_t>(jpeg.size());
      offsets[i] = chunk_offset;
      write_tag("00dc");
      write_u32(sz);
      out.write(reinterpret_cast<const char *>(jpeg.data()), sz);
      if ((sz & 1U) != 0U) {
        const char pad = 0;
        out.write(&pad, 1);
      }
      chunk_offset += 8U + ((sz + 1U) & ~1U);
    }

    // idx1 chunk
    write_tag("idx1");
    write_u32(idx1_size);
    for (uint32_t i = 0U; i < num_frames; ++i) {
      write_tag("00dc");
      write_u32(0x10U); // AVIIF_KEYFRAME
      write_u32(offsets[i]);
      write_u32(static_cast<uint32_t>(jpeg_frames[i].size()));
    }
    out.flush();
    return out.good();
  }

private:
  struct HuffmanTable final {
    std::array<uint16_t, 256> code{};
    std::array<uint8_t, 256> length{};
  };

  struct BitWriter final {
    std::vector<uint8_t> *output = nullptr;
    uint32_t buffer = 0U;
    int32_t bit_count = 0;

    void PutBits(const uint32_t value, const int32_t count) {
      buffer = (buffer << count) | (value & ((1U << count) - 1U));
      bit_count += count;
      while (bit_count >= 8) {
        bit_count -= 8;
        const uint8_t byte = static_cast<uint8_t>((buffer >> bit_count) & 0xFFU);
        output->push_back(byte);
        if (byte == 0xFFU) {
          output->push_back(0x00U);
        }
      }
    }

    void Flush() {
      if (bit_count > 0) {
        PutBits((1U << (8 - bit_count)) - 1U, 8 - bit_count);
      }
    }
  };

  static HuffmanTable BuildHuffmanTable(const uint8_t bits[16], const uint8_t *const vals) {
    HuffmanTable table;
    uint16_t code = 0U;
    int32_t k = 0;
    for (int32_t len = 1; len <= 16; ++len) {
      for (int32_t i = 0; i < bits[len - 1]; ++i) {
        const uint8_t symbol = vals[k];
        ++k;
        table.code[symbol] = code;
        table.length[symbol] = static_cast<uint8_t>(len);
        ++code;
      }
      code <<= 1U;
    }
    return table;
  }

  static void ForwardDct8x8(const float input[64], float output[64]) {
    static const auto kCosTable = []() {
      std::array<std::array<float, 8>, 8> t{};
      constexpr double kPi = 3.14159265358979323846;
      for (int32_t u = 0; u < 8; ++u) {
        const double alpha = (u == 0) ? 0.3535533905932737622 : 0.5;
        for (int32_t x = 0; x < 8; ++x) {
          t[u][x] = static_cast<float>(alpha * std::cos((2.0 * x + 1.0) * u * kPi / 16.0));
        }
      }
      return t;
    }();
    float temp[64];
    for (int32_t y = 0; y < 8; ++y) {
      for (int32_t u = 0; u < 8; ++u) {
        float sum = 0.0F;
        for (int32_t x = 0; x < 8; ++x) {
          sum += input[y * 8 + x] * kCosTable[u][x];
        }
        temp[y * 8 + u] = sum;
      }
    }
    for (int32_t v = 0; v < 8; ++v) {
      for (int32_t u = 0; u < 8; ++u) {
        float sum = 0.0F;
        for (int32_t y = 0; y < 8; ++y) {
          sum += kCosTable[v][y] * temp[y * 8 + u];
        }
        output[v * 8 + u] = sum;
      }
    }
  }

  static int32_t ValueCategory(const int32_t value) {
    int32_t abs_v = value < 0 ? -value : value;
    int32_t bits = 0;
    while (abs_v > 0) {
      abs_v >>= 1;
      ++bits;
    }
    return bits;
  }

  static void EncodeDctBlock(const float block[64], const uint8_t quant[64],
                             const HuffmanTable &dc_table, const HuffmanTable &ac_table,
                             int32_t *const prev_dc, BitWriter *const writer) {
    static constexpr uint8_t kZigZag[64] = {
        0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    };
    float dct[64];
    ForwardDct8x8(block, dct);
    int32_t zz[64];
    for (int32_t i = 0; i < 64; ++i) {
      const float scaled = dct[kZigZag[i]] / static_cast<float>(quant[i]);
      zz[i] = static_cast<int32_t>(std::lround(scaled));
    }
    const int32_t diff = zz[0] - *prev_dc;
    *prev_dc = zz[0];
    const int32_t dc_cat = ValueCategory(diff);
    writer->PutBits(dc_table.code[dc_cat], dc_table.length[dc_cat]);
    if (dc_cat > 0) {
      const uint32_t mag =
          diff < 0 ? static_cast<uint32_t>(diff + ((1 << dc_cat) - 1)) : static_cast<uint32_t>(diff);
      writer->PutBits(mag, dc_cat);
    }
    int32_t zero_run = 0;
    for (int32_t i = 1; i < 64; ++i) {
      const int32_t ac = zz[i];
      if (ac == 0) {
        ++zero_run;
        continue;
      }
      while (zero_run >= 16) {
        writer->PutBits(ac_table.code[0xF0], ac_table.length[0xF0]);
        zero_run -= 16;
      }
      const int32_t ac_cat = ValueCategory(ac);
      const uint8_t sym = static_cast<uint8_t>((zero_run << 4) | ac_cat);
      writer->PutBits(ac_table.code[sym], ac_table.length[sym]);
      const uint32_t mag =
          ac < 0 ? static_cast<uint32_t>(ac + ((1 << ac_cat) - 1)) : static_cast<uint32_t>(ac);
      writer->PutBits(mag, ac_cat);
      zero_run = 0;
    }
    if (zero_run > 0) {
      writer->PutBits(ac_table.code[0x00], ac_table.length[0x00]); // EOB
    }
  }

  // Standard Baseline DCT JPEG (YCbCr 4:2:0, JFIF) encoder producing I420-compatible frames.
  static bool EncodeRgbToJpeg(const std::vector<uint8_t> &rgb, const int32_t width_px,
                              const int32_t height_px, std::vector<uint8_t> *const jpeg_out) {
    OMNI_RETURN_VAL_IF(jpeg_out == nullptr || width_px <= 0 || height_px <= 0 ||
                           rgb.size() != static_cast<size_t>(width_px) * height_px * 3U,
                       false);
    // High-quality (Q~90) zigzag-ordered luminance & chrominance quantization tables.
    static constexpr uint8_t kQuantY[64] = {
        3,  2,  2,  3,  2,  2,  3,  3,  3,  3,  4,  3,  3,  4,  5,  8,
        5,  5,  4,  4,  5,  10, 7,  7,  6,  8,  12, 10, 12, 12, 11, 10,
        11, 11, 13, 14, 18, 16, 13, 14, 17, 14, 11, 11, 16, 22, 16, 17,
        19, 20, 21, 21, 21, 12, 15, 23, 24, 22, 20, 24, 18, 20, 21, 20,
    };
    static constexpr uint8_t kQuantC[64] = {
        3,  4,  4,  5,  4,  5,  9,  5,  5,  9,  20, 13, 11, 13, 20, 20,
        20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
        20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
        20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    };
    // Standard ITU-T.81 Annex K Huffman specifications.
    static constexpr uint8_t kDcYBits[16] = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
    static constexpr uint8_t kDcYVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    static constexpr uint8_t kDcCBits[16] = {0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
    static constexpr uint8_t kDcCVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    static constexpr uint8_t kAcYBits[16] = {0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125};
    static constexpr uint8_t kAcYVals[162] = {
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51,
        0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1,
        0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18,
        0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
        0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57,
        0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92,
        0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
        0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
        0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8,
        0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2,
        0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    };
    static constexpr uint8_t kAcCBits[16] = {0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119};
    static constexpr uint8_t kAcCVals[162] = {
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07,
        0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09,
        0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25,
        0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
        0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74,
        0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
        0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
        0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6,
        0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2,
        0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    };
    static const HuffmanTable kDcY = BuildHuffmanTable(kDcYBits, kDcYVals);
    static const HuffmanTable kDcC = BuildHuffmanTable(kDcCBits, kDcCVals);
    static const HuffmanTable kAcY = BuildHuffmanTable(kAcYBits, kAcYVals);
    static const HuffmanTable kAcC = BuildHuffmanTable(kAcCBits, kAcCVals);

    jpeg_out->clear();
    jpeg_out->reserve(32768U);
    auto emit_u8 = [jpeg_out](const uint8_t b) { jpeg_out->push_back(b); };
    auto emit_u16 = [jpeg_out](const uint16_t v) {
      jpeg_out->push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
      jpeg_out->push_back(static_cast<uint8_t>(v & 0xFFU));
    };
    auto emit_bytes = [jpeg_out](const uint8_t *const data, const size_t count) {
      jpeg_out->insert(jpeg_out->end(), data, data + count);
    };

    // SOI + APP0 (JFIF 1.1)
    emit_u16(0xFFD8U);
    static constexpr uint8_t kApp0[18] = {
        0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01,
        0x00, 0x00,
    };
    emit_bytes(kApp0, sizeof(kApp0));

    // DQT (table 0 = Y, table 1 = Cb/Cr)
    emit_u16(0xFFDBU);
    emit_u16(67U);
    emit_u8(0U);
    emit_bytes(kQuantY, 64U);
    emit_u16(0xFFDBU);
    emit_u16(67U);
    emit_u8(1U);
    emit_bytes(kQuantC, 64U);

    // SOF0 (Baseline DCT, 8-bit, 3 components, YCbCr 4:2:0 -> I420)
    emit_u16(0xFFC0U);
    emit_u16(17U);
    emit_u8(8U);
    emit_u16(static_cast<uint16_t>(height_px));
    emit_u16(static_cast<uint16_t>(width_px));
    emit_u8(3U);
    emit_u8(1U);
    emit_u8(0x22U); // Y: 2x2 sampling
    emit_u8(0U);
    emit_u8(2U);
    emit_u8(0x11U); // Cb: 1x1 sampling
    emit_u8(1U);
    emit_u8(3U);
    emit_u8(0x11U); // Cr: 1x1 sampling
    emit_u8(1U);

    // DHT (4 standard tables)
    auto emit_dht = [&](const uint8_t id, const uint8_t bits[16], const uint8_t *const vals,
                        const size_t val_count) {
      emit_u16(0xFFC4U);
      emit_u16(static_cast<uint16_t>(3U + 16U + val_count));
      emit_u8(id);
      emit_bytes(bits, 16U);
      emit_bytes(vals, val_count);
    };
    emit_dht(0x00U, kDcYBits, kDcYVals, sizeof(kDcYVals));
    emit_dht(0x10U, kAcYBits, kAcYVals, sizeof(kAcYVals));
    emit_dht(0x01U, kDcCBits, kDcCVals, sizeof(kDcCVals));
    emit_dht(0x11U, kAcCBits, kAcCVals, sizeof(kAcCVals));

    // SOS
    emit_u16(0xFFDAU);
    emit_u16(12U);
    emit_u8(3U);
    emit_u8(1U);
    emit_u8(0x00U);
    emit_u8(2U);
    emit_u8(0x11U);
    emit_u8(3U);
    emit_u8(0x11U);
    emit_u8(0U);
    emit_u8(63U);
    emit_u8(0U);

    // Encode 16x16 MCUs (four 8x8 Y blocks, one 8x8 Cb block, one 8x8 Cr block).
    BitWriter writer{jpeg_out, 0U, 0};
    int32_t prev_dc_y = 0;
    int32_t prev_dc_cb = 0;
    int32_t prev_dc_cr = 0;
    auto sample_rgb = [&](const int32_t x, const int32_t y, float *const r, float *const g,
                          float *const b) {
      const int32_t cx = std::clamp(x, 0, width_px - 1);
      const int32_t cy = std::clamp(y, 0, height_px - 1);
      const size_t idx = (static_cast<size_t>(cy) * width_px + cx) * 3U;
      *r = static_cast<float>(rgb[idx]);
      *g = static_cast<float>(rgb[idx + 1U]);
      *b = static_cast<float>(rgb[idx + 2U]);
    };

    for (int32_t mcu_y = 0; mcu_y < height_px; mcu_y += 16) {
      for (int32_t mcu_x = 0; mcu_x < width_px; mcu_x += 16) {
        float y_block[64];
        float cb_block[64];
        float cr_block[64];
        for (int32_t by = 0; by < 2; ++by) {
          for (int32_t bx = 0; bx < 2; ++bx) {
            for (int32_t py = 0; py < 8; ++py) {
              for (int32_t px = 0; px < 8; ++px) {
                float r = 0.0F;
                float g = 0.0F;
                float b = 0.0F;
                sample_rgb(mcu_x + bx * 8 + px, mcu_y + by * 8 + py, &r, &g, &b);
                y_block[py * 8 + px] = (0.299F * r + 0.587F * g + 0.114F * b) - 128.0F;
              }
            }
            EncodeDctBlock(y_block, kQuantY, kDcY, kAcY, &prev_dc_y, &writer);
          }
        }
        for (int32_t py = 0; py < 8; ++py) {
          for (int32_t px = 0; px < 8; ++px) {
            float cb_sum = 0.0F;
            float cr_sum = 0.0F;
            for (int32_t dy = 0; dy < 2; ++dy) {
              for (int32_t dx = 0; dx < 2; ++dx) {
                float r = 0.0F;
                float g = 0.0F;
                float b = 0.0F;
                sample_rgb(mcu_x + px * 2 + dx, mcu_y + py * 2 + dy, &r, &g, &b);
                cb_sum += (-0.168736F * r - 0.331264F * g + 0.5F * b);
                cr_sum += (0.5F * r - 0.418688F * g - 0.081312F * b);
              }
            }
            cb_block[py * 8 + px] = 0.25F * cb_sum;
            cr_block[py * 8 + px] = 0.25F * cr_sum;
          }
        }
        EncodeDctBlock(cb_block, kQuantC, kDcC, kAcC, &prev_dc_cb, &writer);
        EncodeDctBlock(cr_block, kQuantC, kDcC, kAcC, &prev_dc_cr, &writer);
      }
    }
    writer.Flush();
    emit_u16(0xFFD9U); // EOI
    return true;
  }
  static void SetPixel(const int32_t width_px, const int32_t height_px, const int32_t x,
                       const int32_t y, const std::array<uint8_t, 3> &rgb,
                       std::vector<uint8_t> *const frame) {
    if (x < 0 || x >= width_px || y < 0 || y >= height_px) {
      return;
    }
    const size_t offset = (static_cast<size_t>(y) * width_px + x) * 3U;
    (*frame)[offset] = rgb[0];
    (*frame)[offset + 1U] = rgb[1];
    (*frame)[offset + 2U] = rgb[2];
  }

  static void DrawCircle(const int32_t width_px, const int32_t height_px, const int32_t cx,
                         const int32_t cy, const int32_t radius_px,
                         const std::array<uint8_t, 3> &rgb, std::vector<uint8_t> *const frame) {
    const int32_t r2 = radius_px * radius_px;
    for (int32_t dy = -radius_px; dy <= radius_px; ++dy) {
      for (int32_t dx = -radius_px; dx <= radius_px; ++dx) {
        if (dx * dx + dy * dy <= r2) {
          SetPixel(width_px, height_px, cx + dx, cy + dy, rgb, frame);
        }
      }
    }
  }

  static void DrawLine(const int32_t width_px, const int32_t height_px, const int32_t x0,
                       const int32_t y0, const int32_t x1, const int32_t y1,
                       const int32_t thickness_px, const std::array<uint8_t, 3> &rgb,
                       std::vector<uint8_t> *const frame) {
    const int32_t dx = x1 - x0;
    const int32_t dy = y1 - y0;
    const int32_t steps = std::max(std::abs(dx), std::abs(dy));
    if (steps == 0) {
      DrawCircle(width_px, height_px, x0, y0, thickness_px, rgb, frame);
      return;
    }
    for (int32_t i = 0; i <= steps; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(steps);
      const int32_t x = static_cast<int32_t>(std::lround(x0 + t * dx));
      const int32_t y = static_cast<int32_t>(std::lround(y0 + t * dy));
      DrawCircle(width_px, height_px, x, y, thickness_px, rgb, frame);
    }
  }
};

} // namespace example
} // namespace omni_runtime

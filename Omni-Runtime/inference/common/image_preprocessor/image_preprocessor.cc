#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "Omni-Runtime/inference/common/image_preprocessor/jpeg_decoder.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {

bool ImagePreprocessor::LoadImage(const std::string &image_path, std::vector<uint8_t> *const pixels,
                                  int32_t *const width_pixels, int32_t *const height_pixels) {
  return LoadImage(image_path, false, pixels, width_pixels, height_pixels);
}

bool ImagePreprocessor::LoadImage(const std::string &image_path, const bool use_stb_decoder,
                                  std::vector<uint8_t> *const pixels, int32_t *const width_pixels,
                                  int32_t *const height_pixels) {
  OMNI_RETURN_VAL_IF_LOG(pixels == nullptr || width_pixels == nullptr || height_pixels == nullptr,
                         false, ERROR, "Image output is null");
  const std::unique_ptr<FILE, int (*)(FILE *)> file(std::fopen(image_path.c_str(), "rb"),
                                                    &std::fclose);
  OMNI_RETURN_VAL_IF_LOG(file == nullptr, false, ERROR, "Cannot open image: " << image_path);
  const int first = std::fgetc(file.get());
  const int second = std::fgetc(file.get());
  OMNI_RETURN_VAL_IF_LOG(std::fseek(file.get(), 0L, SEEK_SET) != 0, false, ERROR,
                         "Cannot rewind image: " << image_path);
  if (!use_stb_decoder && first == 0xFF && second == 0xD8) {
    OMNI_RETURN_VAL_IF_LOG(!JpegDecoder::Load(file.get(), pixels, width_pixels, height_pixels),
                           false, ERROR, "JPEG image decode failed: " << image_path);
    return true;
  }
  int source_width = 0;
  int source_height = 0;
  int channel_count = 0;
  const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> source(
      stbi_load_from_file(file.get(), &source_width, &source_height, &channel_count, 3),
      &stbi_image_free);
  OMNI_RETURN_VAL_IF_LOG(source == nullptr || source_width <= 0 || source_height <= 0, false, ERROR,
                         "Image decode failed: " << image_path);
  const uint64_t size_bytes = static_cast<uint64_t>(source_width) * source_height * 3U;
  OMNI_RETURN_VAL_IF_LOG(size_bytes > pixels->max_size(), false, ERROR,
                         "Image dimensions exceed RGB storage capacity: " << image_path);
  pixels->assign(source.get(), source.get() + static_cast<size_t>(size_bytes));
  *width_pixels = source_width;
  *height_pixels = source_height;
  return true;
}

bool ImagePreprocessor::MakeGrid(const int32_t source_width_pixels,
                                 const int32_t source_height_pixels, const int32_t patch_size,
                                 const int32_t merge_size, ImagePatchGrid *const grid) {
  OMNI_RETURN_VAL_IF_LOG(grid == nullptr || source_width_pixels <= 0 || source_height_pixels <= 0 ||
                             patch_size <= 0 || merge_size <= 0,
                         false, ERROR, "Invalid image patch grid inputs");
  const int64_t alignment = static_cast<int64_t>(patch_size) * merge_size;
  const auto aligned_size = [alignment](const int32_t size_pixels) {
    return (size_pixels + alignment - 1) / alignment * alignment;
  };
  const int64_t width_pixels = aligned_size(source_width_pixels);
  const int64_t height_pixels = aligned_size(source_height_pixels);
  const int64_t max_dimension = std::numeric_limits<int32_t>::max();
  OMNI_RETURN_VAL_IF_LOG(width_pixels > max_dimension || height_pixels > max_dimension, false,
                         ERROR, "Aligned image dimensions exceed the supported range");
  const int64_t width_patches = width_pixels / patch_size;
  const int64_t height_patches = height_pixels / patch_size;
  const int64_t token_count = width_patches * height_patches;
  OMNI_RETURN_VAL_IF_LOG(token_count > max_dimension, false, ERROR,
                         "Image patch token count exceeds the supported range");
  *grid = {.height_patches = static_cast<int32_t>(height_patches),
           .width_patches = static_cast<int32_t>(width_patches),
           .token_count = static_cast<int32_t>(token_count),
           .merged_token_count =
               static_cast<int32_t>(token_count / (static_cast<int64_t>(merge_size) * merge_size))};
  return true;
}

bool ImagePreprocessor::MakeBoundedGrid(const int32_t source_width_pixels,
                                        const int32_t source_height_pixels,
                                        const int32_t patch_size, const int32_t merge_size,
                                        const int32_t max_merged_tokens,
                                        ImagePatchGrid *const grid) {
  OMNI_RETURN_VAL_IF_LOG(grid == nullptr || max_merged_tokens <= 0, false, ERROR,
                         "Invalid bounded image grid arguments");
  OMNI_RETURN_VAL_IF(
      !MakeGrid(source_width_pixels, source_height_pixels, patch_size, merge_size, grid), false);
  if (grid->merged_token_count <= max_merged_tokens) {
    return true;
  }
  const int64_t alignment = static_cast<int64_t>(patch_size) * merge_size;
  const double scale =
      std::sqrt(static_cast<double>(max_merged_tokens) / static_cast<double>(grid->merged_token_count));
  int64_t merged_w = std::max<int64_t>(
      1, static_cast<int64_t>(std::floor(static_cast<double>(source_width_pixels) * scale / alignment)));
  int64_t merged_h = std::max<int64_t>(
      1, static_cast<int64_t>(std::floor(static_cast<double>(source_height_pixels) * scale / alignment)));
  while (merged_w * merged_h > max_merged_tokens) {
    if (merged_w >= merged_h && merged_w > 1) {
      --merged_w;
    } else if (merged_h > 1) {
      --merged_h;
    } else {
      break;
    }
  }
  const int64_t width_patches = merged_w * merge_size;
  const int64_t height_patches = merged_h * merge_size;
  *grid = {.height_patches = static_cast<int32_t>(height_patches),
           .width_patches = static_cast<int32_t>(width_patches),
           .token_count = static_cast<int32_t>(width_patches * height_patches),
           .merged_token_count = static_cast<int32_t>(merged_w * merged_h)};
  return true;
}

bool ImagePreprocessor::ResizeRgbBilinear(const std::vector<uint8_t> &source_pixels,
                                          const int32_t source_width_pixels,
                                          const int32_t source_height_pixels,
                                          const int32_t target_width_pixels,
                                          const int32_t target_height_pixels,
                                          std::vector<uint8_t> *const resized_pixels) {
  OMNI_RETURN_VAL_IF_LOG(resized_pixels == nullptr || source_width_pixels <= 0 ||
                             source_height_pixels <= 0 || target_width_pixels <= 0 ||
                             target_height_pixels <= 0,
                         false, ERROR, "Invalid RGB resize dimensions");
  const size_t expected_source_bytes =
      static_cast<size_t>(source_width_pixels) * static_cast<size_t>(source_height_pixels) * 3U;
  OMNI_RETURN_VAL_IF_LOG(source_pixels.size() < expected_source_bytes, false, ERROR,
                         "Source RGB buffer smaller than dimensions");
  resized_pixels->resize(
      static_cast<size_t>(target_width_pixels) * static_cast<size_t>(target_height_pixels) * 3U);
  const float scale_x = static_cast<float>(source_width_pixels) / target_width_pixels;
  const float scale_y = static_cast<float>(source_height_pixels) / target_height_pixels;
  for (int32_t ty = 0; ty < target_height_pixels; ++ty) {
    const float sy = std::clamp((static_cast<float>(ty) + 0.5F) * scale_y - 0.5F, 0.0F,
                                static_cast<float>(source_height_pixels - 1));
    const int32_t y0 = static_cast<int32_t>(std::floor(sy));
    const int32_t y1 = std::min(y0 + 1, source_height_pixels - 1);
    const float wy = sy - static_cast<float>(y0);
    for (int32_t tx = 0; tx < target_width_pixels; ++tx) {
      const float sx = std::clamp((static_cast<float>(tx) + 0.5F) * scale_x - 0.5F, 0.0F,
                                  static_cast<float>(source_width_pixels - 1));
      const int32_t x0 = static_cast<int32_t>(std::floor(sx));
      const int32_t x1 = std::min(x0 + 1, source_width_pixels - 1);
      const float wx = sx - static_cast<float>(x0);
      const size_t i00 = (static_cast<size_t>(y0) * source_width_pixels + x0) * 3U;
      const size_t i01 = (static_cast<size_t>(y0) * source_width_pixels + x1) * 3U;
      const size_t i10 = (static_cast<size_t>(y1) * source_width_pixels + x0) * 3U;
      const size_t i11 = (static_cast<size_t>(y1) * source_width_pixels + x1) * 3U;
      const size_t dst = (static_cast<size_t>(ty) * target_width_pixels + tx) * 3U;
      for (size_t c = 0U; c < 3U; ++c) {
        const float top = static_cast<float>(source_pixels[i00 + c]) * (1.0F - wx) +
                          static_cast<float>(source_pixels[i01 + c]) * wx;
        const float bot = static_cast<float>(source_pixels[i10 + c]) * (1.0F - wx) +
                          static_cast<float>(source_pixels[i11 + c]) * wx;
        const float val = top * (1.0F - wy) + bot * wy;
        (*resized_pixels)[dst + c] =
            static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
      }
    }
  }
  return true;
}

namespace {

double CubicKeysWeight(double x) {
  x = std::fabs(x);
  if (x < 1.0) {
    return (1.5 * x - 2.5) * x * x + 1.0;
  }
  if (x < 2.0) {
    return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  }
  return 0.0;
}

struct AxisWeights final {
  int32_t start = 0;
  int32_t count = 0;
  std::vector<float> weights;
};

void BuildBicubicAxisWeights(const int32_t source_size, const int32_t target_size,
                             std::vector<AxisWeights> *const table) {
  table->resize(static_cast<size_t>(target_size));
  const double scale = static_cast<double>(source_size) / static_cast<double>(target_size);
  const double filter_scale = std::max(scale, 1.0);
  const double support = 2.0 * filter_scale;
  const double inv_scale = 1.0 / filter_scale;
  for (int32_t dst = 0; dst < target_size; ++dst) {
    const double center = (static_cast<double>(dst) + 0.5) * scale;
    const int32_t begin = std::max<int32_t>(0, static_cast<int32_t>(std::floor(center - support)));
    const int32_t end =
        std::min<int32_t>(source_size, static_cast<int32_t>(std::ceil(center + support)));
    AxisWeights entry;
    entry.start = begin;
    entry.count = std::max<int32_t>(1, end - begin);
    entry.weights.resize(static_cast<size_t>(entry.count));
    double weight_sum = 0.0;
    for (int32_t idx = 0; idx < entry.count; ++idx) {
      const double dist = (static_cast<double>(begin + idx) + 0.5 - center) * inv_scale;
      const double w = CubicKeysWeight(dist);
      entry.weights[static_cast<size_t>(idx)] = static_cast<float>(w);
      weight_sum += w;
    }
    if (weight_sum > 0.0) {
      const float inv_sum = static_cast<float>(1.0 / weight_sum);
      for (float &w : entry.weights) {
        w *= inv_sum;
      }
    } else {
      entry.weights[0U] = 1.0F;
    }
    (*table)[static_cast<size_t>(dst)] = std::move(entry);
  }
}

} // namespace

bool ImagePreprocessor::ResizeRgbBicubic(const std::vector<uint8_t> &source_pixels,
                                         const int32_t source_width_pixels,
                                         const int32_t source_height_pixels,
                                         const int32_t target_width_pixels,
                                         const int32_t target_height_pixels,
                                         std::vector<uint8_t> *const resized_pixels) {
  OMNI_RETURN_VAL_IF_LOG(resized_pixels == nullptr || source_width_pixels <= 0 ||
                             source_height_pixels <= 0 || target_width_pixels <= 0 ||
                             target_height_pixels <= 0,
                         false, ERROR, "Invalid RGB bicubic resize dimensions");
  const size_t expected_source_bytes =
      static_cast<size_t>(source_width_pixels) * static_cast<size_t>(source_height_pixels) * 3U;
  OMNI_RETURN_VAL_IF_LOG(source_pixels.size() < expected_source_bytes, false, ERROR,
                         "Source RGB buffer smaller than dimensions");
  std::vector<AxisWeights> x_weights;
  std::vector<AxisWeights> y_weights;
  BuildBicubicAxisWeights(source_width_pixels, target_width_pixels, &x_weights);
  BuildBicubicAxisWeights(source_height_pixels, target_height_pixels, &y_weights);

  // Horizontal pass: [source_height, target_width, 3] in float32.
  std::vector<float> horizontal(
      static_cast<size_t>(source_height_pixels) * static_cast<size_t>(target_width_pixels) * 3U,
      0.0F);
  for (int32_t sy = 0; sy < source_height_pixels; ++sy) {
    const size_t src_row = static_cast<size_t>(sy) * static_cast<size_t>(source_width_pixels) * 3U;
    const size_t dst_row = static_cast<size_t>(sy) * static_cast<size_t>(target_width_pixels) * 3U;
    for (int32_t tx = 0; tx < target_width_pixels; ++tx) {
      const AxisWeights &wx = x_weights[static_cast<size_t>(tx)];
      float r = 0.0F;
      float g = 0.0F;
      float b = 0.0F;
      for (int32_t k = 0; k < wx.count; ++k) {
        const float w = wx.weights[static_cast<size_t>(k)];
        const size_t src_idx = src_row + static_cast<size_t>(wx.start + k) * 3U;
        r += w * static_cast<float>(source_pixels[src_idx + 0U]);
        g += w * static_cast<float>(source_pixels[src_idx + 1U]);
        b += w * static_cast<float>(source_pixels[src_idx + 2U]);
      }
      const size_t dst_idx = dst_row + static_cast<size_t>(tx) * 3U;
      horizontal[dst_idx + 0U] = r;
      horizontal[dst_idx + 1U] = g;
      horizontal[dst_idx + 2U] = b;
    }
  }

  // Vertical pass: [target_height, target_width, 3] quantized to uint8.
  resized_pixels->resize(
      static_cast<size_t>(target_width_pixels) * static_cast<size_t>(target_height_pixels) * 3U);
  for (int32_t ty = 0; ty < target_height_pixels; ++ty) {
    const AxisWeights &wy = y_weights[static_cast<size_t>(ty)];
    const size_t dst_row = static_cast<size_t>(ty) * static_cast<size_t>(target_width_pixels) * 3U;
    for (int32_t tx = 0; tx < target_width_pixels; ++tx) {
      float r = 0.0F;
      float g = 0.0F;
      float b = 0.0F;
      for (int32_t k = 0; k < wy.count; ++k) {
        const float w = wy.weights[static_cast<size_t>(k)];
        const size_t h_idx =
            (static_cast<size_t>(wy.start + k) * static_cast<size_t>(target_width_pixels) +
             static_cast<size_t>(tx)) *
            3U;
        r += w * horizontal[h_idx + 0U];
        g += w * horizontal[h_idx + 1U];
        b += w * horizontal[h_idx + 2U];
      }
      const size_t dst_idx = dst_row + static_cast<size_t>(tx) * 3U;
      (*resized_pixels)[dst_idx + 0U] =
          static_cast<uint8_t>(std::clamp(std::lround(r), 0L, 255L));
      (*resized_pixels)[dst_idx + 1U] =
          static_cast<uint8_t>(std::clamp(std::lround(g), 0L, 255L));
      (*resized_pixels)[dst_idx + 2U] =
          static_cast<uint8_t>(std::clamp(std::lround(b), 0L, 255L));
    }
  }
  return true;
}

} // namespace inference
} // namespace omni_runtime

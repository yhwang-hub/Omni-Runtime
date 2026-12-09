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

} // namespace inference
} // namespace omni_runtime

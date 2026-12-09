#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor_define.h"

namespace omni_runtime {
namespace inference {

class ImagePreprocessor final {
public:
  static bool LoadImage(const std::string &image_path, std::vector<uint8_t> *const pixels,
                        int32_t *const width_pixels, int32_t *const height_pixels);
  static bool LoadImage(const std::string &image_path, const bool use_stb_decoder,
                        std::vector<uint8_t> *const pixels, int32_t *const width_pixels,
                        int32_t *const height_pixels);
  static bool MakeGrid(const int32_t source_width_pixels, const int32_t source_height_pixels,
                       const int32_t patch_size, const int32_t merge_size,
                       ImagePatchGrid *const grid);
  static bool MakeBoundedGrid(const int32_t source_width_pixels, const int32_t source_height_pixels,
                              const int32_t patch_size, const int32_t merge_size,
                              const int32_t max_merged_tokens, ImagePatchGrid *const grid);
  static bool ResizeRgbBilinear(const std::vector<uint8_t> &source_pixels,
                                const int32_t source_width_pixels,
                                const int32_t source_height_pixels,
                                const int32_t target_width_pixels,
                                const int32_t target_height_pixels,
                                std::vector<uint8_t> *const resized_pixels);
  static bool ResizeRgbBicubic(const std::vector<uint8_t> &source_pixels,
                               const int32_t source_width_pixels,
                               const int32_t source_height_pixels,
                               const int32_t target_width_pixels,
                               const int32_t target_height_pixels,
                               std::vector<uint8_t> *const resized_pixels);
};

} // namespace inference
} // namespace omni_runtime

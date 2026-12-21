#pragma once
#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace hwc_patch_preprocess_kernel {

// Cosmos3-Edge / SigLIP2 patchifier: converts an RGB uint8 image [height, width, 3] into
// 2x2 block-major HWC patches [grid_h * grid_w, patch_size * patch_size * 3] normalized by
// (pixel - 127.5) / 127.5 (mean=0.5, std=0.5, rescale=1/255).
template <typename T>
__global__ void HwcPatchPreprocessImpl(const uint8_t *const __restrict__ source,
                                       const int32_t width_pixels, const int32_t height_pixels,
                                       const int32_t patch_size, const int32_t merge_size,
                                       T *const __restrict__ destination) {
  const uint64_t pixel_count = static_cast<uint64_t>(width_pixels) * height_pixels;
  const uint64_t batch_offset = static_cast<uint64_t>(blockIdx.y) * pixel_count * 3U;
  const uint8_t *const batch_source = source + batch_offset;
  T *const batch_destination = destination + batch_offset;
  uint64_t pixel_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const int32_t grid_width = width_pixels / patch_size;
  const int32_t merged_width = grid_width / merge_size;
  const int32_t local_area = merge_size * merge_size;
  const int32_t patch_area = patch_size * patch_size;
  constexpr float kInvHalfRange = 1.0f / 127.5f;

  for (; pixel_index < pixel_count; pixel_index += stride) {
    const int32_t row = static_cast<int32_t>(pixel_index / width_pixels);
    const int32_t col = static_cast<int32_t>(pixel_index - static_cast<uint64_t>(row) * width_pixels);
    const int32_t patch_row = row / patch_size;
    const int32_t patch_col = col / patch_size;
    const int32_t group_row = patch_row / merge_size;
    const int32_t group_col = patch_col / merge_size;
    const int32_t local_row = patch_row - group_row * merge_size;
    const int32_t local_col = patch_col - group_col * merge_size;
    const int32_t out_patch =
        (group_row * merged_width + group_col) * local_area + local_row * merge_size + local_col;
    const int32_t local_pixel = (row % patch_size) * patch_size + (col % patch_size);
    const uint8_t *const src = batch_source + pixel_index * 3U;
    const int64_t dst_base =
        (static_cast<int64_t>(out_patch) * patch_area + local_pixel) * 3;
#pragma unroll
    for (int32_t channel = 0; channel < 3; ++channel) {
      const float normalized = (static_cast<float>(src[channel]) - 127.5f) * kInvHalfRange;
      batch_destination[dst_base + channel] = FromFloat<T>(normalized);
    }
  }
}

} // namespace hwc_patch_preprocess_kernel
} // namespace kernels
} // namespace omni_runtime

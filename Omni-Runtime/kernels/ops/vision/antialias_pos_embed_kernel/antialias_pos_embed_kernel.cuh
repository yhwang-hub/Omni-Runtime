#pragma once
#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace antialias_pos_embed_kernel {

constexpr int32_t kMaxFilterTaps = 32;

__device__ __forceinline__ void ComputeBilinearAntialiasWeights(
    const int32_t out_index, const int32_t in_size, const int32_t out_size,
    int32_t *const begin_out, int32_t *const count_out, float *const weights) {
  const float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
  const float inv_scale = scale >= 1.0f ? (1.0f / scale) : 1.0f;
  const float support = scale >= 1.0f ? scale : 1.0f;
  const float center = scale * (static_cast<float>(out_index) + 0.5f);
  const int32_t begin = max(static_cast<int32_t>(floorf(center - support + 0.5f)), 0);
  const int32_t end = min(static_cast<int32_t>(floorf(center + support + 0.5f)), in_size);
  const int32_t count = min(max(end - begin, 0), kMaxFilterTaps);
  float sum = 0.0f;
  for (int32_t k = 0; k < count; ++k) {
    const float dist = fabsf((static_cast<float>(begin + k) - center + 0.5f) * inv_scale);
    const float w = fmaxf(0.0f, 1.0f - dist);
    weights[k] = w;
    sum += w;
  }
  const float inv_sum = sum > 0.0f ? (1.0f / sum) : 0.0f;
  for (int32_t k = 0; k < count; ++k) {
    weights[k] *= inv_sum;
  }
  *begin_out = begin;
  *count_out = count;
}

// Antialiased bilinear interpolation (align_corners=False, antialias=True) of a square learned
// vision position table [position_grid_size^2, hidden_size] added to block-major patch embeddings.
// One CTA per output patch caches the 1D horizontal/vertical filter taps in shared memory so all
// 256 threads stream coalesced hidden_size channels without repeating coordinate math.
template <typename T>
__global__ void AntialiasPositionEmbeddingImpl(const T *const __restrict__ input,
                                               const T *const __restrict__ position_weight,
                                               const int32_t grid_height, const int32_t grid_width,
                                               const int32_t position_grid_size,
                                               const int32_t hidden_size, const int32_t merge_size,
                                               T *const __restrict__ output) {
  const int32_t out_patch = static_cast<int32_t>(blockIdx.x);
  const int32_t total_patches = grid_height * grid_width;
  if (out_patch >= total_patches) {
    return;
  }

  __shared__ int32_t y_begin;
  __shared__ int32_t y_count;
  __shared__ int32_t x_begin;
  __shared__ int32_t x_count;
  __shared__ float y_weights[kMaxFilterTaps];
  __shared__ float x_weights[kMaxFilterTaps];

  if (threadIdx.x == 0) {
    const int32_t local_area = merge_size * merge_size;
    const int32_t group = out_patch / local_area;
    const int32_t local = out_patch - group * local_area;
    const int32_t merged_width = grid_width / merge_size;
    const int32_t patch_row = (group / merged_width) * merge_size + (local / merge_size);
    const int32_t patch_col = (group % merged_width) * merge_size + (local % merge_size);
    ComputeBilinearAntialiasWeights(patch_row, position_grid_size, grid_height, &y_begin, &y_count,
                                    y_weights);
    ComputeBilinearAntialiasWeights(patch_col, position_grid_size, grid_width, &x_begin, &x_count,
                                    x_weights);
  }
  __syncthreads();

  const int64_t batch_offset =
      static_cast<int64_t>(blockIdx.y) * total_patches * hidden_size;
  const int64_t patch_offset = batch_offset + static_cast<int64_t>(out_patch) * hidden_size;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size;
       d += static_cast<int32_t>(blockDim.x)) {
    float pos_value = 0.0f;
    for (int32_t ky = 0; ky < y_count; ++ky) {
      const float wy = y_weights[ky];
      const int64_t row_base = static_cast<int64_t>(y_begin + ky) * position_grid_size;
      for (int32_t kx = 0; kx < x_count; ++kx) {
        const int64_t src_index = (row_base + (x_begin + kx)) * hidden_size + d;
        pos_value = fmaf(wy * x_weights[kx], ToFloat(position_weight[src_index]), pos_value);
      }
    }
    const T rounded_pos = FromFloat<T>(pos_value);
    output[patch_offset + d] =
        FromFloat<T>(ToFloat(input[patch_offset + d]) + ToFloat(rounded_pos));
  }
}

} // namespace antialias_pos_embed_kernel
} // namespace kernels
} // namespace omni_runtime

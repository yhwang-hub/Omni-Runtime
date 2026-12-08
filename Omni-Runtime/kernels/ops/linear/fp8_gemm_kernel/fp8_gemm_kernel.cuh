#pragma once

#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>
#include <kernels/ops/linear/matmul_kernel/matmul_kernel.cuh>
#include <kernels/ops/linear/matmul_kernel/tensor_core.cuh>

namespace omni_runtime {
namespace kernels {
namespace fp8_gemm_kernel {

__device__ __forceinline__ void DecodeFp8x4(const uint32_t packed, float *const out) {
  DecodeFp8E4M3x4(packed, out);
}

__device__ __forceinline__ void Fp8Mma(const uint32_t (&a)[4], const uint32_t (&b)[2],
                                       float *const c) {
#if __CUDA_ARCH__ >= 890
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  asm volatile("trap;");
#endif
}

template <int32_t kIsAligned>
__device__ __forceinline__ void Copy16AsyncOrSync(uint8_t *const dst, const uint8_t *const src,
                                                  const bool is_valid) {
  if constexpr (kIsAligned != 0) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(smem_addr), "l"(src), "r"(is_valid ? 16 : 0));
  } else {
    uint4 zero = {0U, 0U, 0U, 0U};
    if (is_valid) {
      uint8_t *const bytes = reinterpret_cast<uint8_t *>(&zero);
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        bytes[i] = src[i];
      }
    }
    *reinterpret_cast<uint4 *>(dst) = zero;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void QuantizeActivationFp8Impl(const T *const input,
                                                                 const int32_t inner,
                                                                 uint8_t *const activation,
                                                                 float *const scales) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t block = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int32_t row = blockIdx.y;
  const int32_t blocks = inner / 128;
  if (block >= blocks) {
    return;
  }
  const uint64_t first = static_cast<uint64_t>(row) * inner + block * 128;
  float values[4];
  float maximum = 1e-12F;
#pragma unroll
  for (int32_t part = 0; part < 4; ++part) {
    values[part] = ToFloat(input[first + part * 32 + lane]);
    maximum = fmaxf(maximum, fabsf(values[part]));
  }
#pragma unroll
  for (int32_t distance = 16; distance > 0; distance >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, distance));
  }
  const float scale = maximum * (1.0F / 448.0F);
  const float inv_scale = __fdividef(1.0F, scale);
  if (lane == 0) {
    scales[static_cast<uint64_t>(row) * blocks + block] = scale;
  }
#pragma unroll
  for (int32_t part = 0; part < 4; ++part) {
    activation[first + part * 32 + lane] = QuantizeFp8E4M3(values[part] * inv_scale);
  }
}

// DeepGEMM-inspired native FP8xFP8 GEMM:
// - Native mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
// - 2-stage cp.async.cg.shared.global double buffering across K=128 blocks
// - Per-128K block-end FP32 scale promotion (1x128 activation scale x 128x128 weight scale)
template <typename T, int32_t kIsAligned, int32_t kBlockM, int32_t kBlockN>
__global__ __launch_bounds__(128) void Fp8TensorGemmImpl(
    const uint8_t *const activation, const float *const activation_scales,
    const uint8_t *const weight, const float *const weight_scales, const int32_t rows,
    const int32_t inner, const int32_t columns, T *const output) {
  static_assert(kBlockM == 16 || kBlockM == 64);
  static_assert(kBlockN == 64);
  constexpr int32_t kStages = 2;
  constexpr int32_t kSmemStride = 144;
  constexpr int32_t kWarpTilesM = kBlockM == 64 ? 2 : 1;
  constexpr int32_t kWarpTilesN = kBlockM == 64 ? 4 : 2;
  __shared__ __align__(16) uint8_t smem_a[kStages][kBlockM][kSmemStride];
  __shared__ __align__(16) uint8_t smem_b[kStages][kBlockN][kSmemStride];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = kBlockM == 64 ? (warp >> 1) : 0;
  const int32_t warp_n = kBlockM == 64 ? (warp & 1) : warp;
  const int32_t warp_row_base = warp_m * (kWarpTilesM * 16);
  const int32_t warp_col_base = warp_n * (kWarpTilesN * 8);

  // Row-major tile swizzling across N-groups to maximize weight L2 reuse.
  const uint64_t tile_id = static_cast<uint64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  const int32_t row_start = static_cast<int32_t>(tile_id % gridDim.y) * kBlockM;
  const int32_t col_start = static_cast<int32_t>(tile_id / gridDim.y) * kBlockN;
  const int32_t blocks = inner / 128;

  float final_acc[kWarpTilesM][kWarpTilesN][4] = {};

  const auto load_stage = [&](const int32_t stage, const int32_t k_block) {
    const int32_t k_offset = k_block * 128;
    const int32_t local_row_step = tid >> 3;
    const int32_t local_col_bytes = (tid & 7) * 16;
#pragma unroll
    for (int32_t row_off = 0; row_off < kBlockM; row_off += 16) {
      const int32_t r = row_off + local_row_step;
      const int32_t g_row = row_start + r;
      Copy16AsyncOrSync<1>(
          &smem_a[stage][r][local_col_bytes],
          activation + static_cast<uint64_t>(g_row) * inner + k_offset + local_col_bytes,
          g_row < rows);
    }
#pragma unroll
    for (int32_t col_off = 0; col_off < kBlockN; col_off += 16) {
      const int32_t c = col_off + local_row_step;
      const int32_t g_col = col_start + c;
      Copy16AsyncOrSync<kIsAligned>(
          &smem_b[stage][c][local_col_bytes],
          weight + static_cast<uint64_t>(g_col) * inner + k_offset + local_col_bytes,
          g_col < columns);
    }
    if constexpr (kIsAligned != 0) {
      asm volatile("cp.async.commit_group;");
    }
  };

  load_stage(0, 0);
  if (blocks > 1) {
    load_stage(1, 1);
  }

  for (int32_t k_block = 0; k_block < blocks; ++k_block) {
    const int32_t stage = k_block & 1;
    if constexpr (kIsAligned != 0) {
      if (k_block + 1 < blocks) {
        asm volatile("cp.async.wait_group 1;");
      } else {
        asm volatile("cp.async.wait_group 0;");
      }
    }
    __syncthreads();

    float block_acc[kWarpTilesM][kWarpTilesN][4] = {};
#pragma unroll
    for (int32_t d = 0; d < 128; d += 32) {
      uint32_t a_frag[kWarpTilesM][4];
#pragma unroll
      for (int32_t tm = 0; tm < kWarpTilesM; ++tm) {
        LoadLeft(reinterpret_cast<const __half *>(&smem_a[stage][0][0]), kSmemStride / 2,
                 (warp_row_base / 16) + tm, lane, d / 2, a_frag[tm]);
      }
#pragma unroll
      for (int32_t tn = 0; tn < kWarpTilesN; ++tn) {
        uint32_t b_frag[2];
        LoadRight(reinterpret_cast<const __half *>(&smem_b[stage][0][0]), kSmemStride / 2,
                  (warp_col_base / 8) + tn, lane, d / 2, b_frag);
#pragma unroll
        for (int32_t tm = 0; tm < kWarpTilesM; ++tm) {
          Fp8Mma(a_frag[tm], b_frag, block_acc[tm][tn]);
        }
      }
    }

    const float w_scale =
        weight_scales[static_cast<uint64_t>(col_start / 128) * blocks + k_block];
#pragma unroll
    for (int32_t tm = 0; tm < kWarpTilesM; ++tm) {
      const int32_t r0 = row_start + warp_row_base + tm * 16 + (lane >> 2);
      const int32_t r1 = r0 + 8;
      const float s0 =
          (r0 < rows ? activation_scales[static_cast<uint64_t>(r0) * blocks + k_block] : 0.0F) *
          w_scale;
      const float s1 =
          (r1 < rows ? activation_scales[static_cast<uint64_t>(r1) * blocks + k_block] : 0.0F) *
          w_scale;
#pragma unroll
      for (int32_t tn = 0; tn < kWarpTilesN; ++tn) {
        final_acc[tm][tn][0] = fmaf(block_acc[tm][tn][0], s0, final_acc[tm][tn][0]);
        final_acc[tm][tn][1] = fmaf(block_acc[tm][tn][1], s0, final_acc[tm][tn][1]);
        final_acc[tm][tn][2] = fmaf(block_acc[tm][tn][2], s1, final_acc[tm][tn][2]);
        final_acc[tm][tn][3] = fmaf(block_acc[tm][tn][3], s1, final_acc[tm][tn][3]);
      }
    }

    __syncthreads();
    if (k_block + 2 < blocks) {
      load_stage(stage, k_block + 2);
    }
  }

#pragma unroll
  for (int32_t tm = 0; tm < kWarpTilesM; ++tm) {
    const int32_t r0 = row_start + warp_row_base + tm * 16 + (lane >> 2);
    const int32_t r1 = r0 + 8;
#pragma unroll
    for (int32_t tn = 0; tn < kWarpTilesN; ++tn) {
      const int32_t c0 = col_start + warp_col_base + tn * 8 + ((lane & 3) << 1);
      if (r0 < rows && c0 + 1 < columns) {
        output[static_cast<uint64_t>(r0) * columns + c0] = FromFloat<T>(final_acc[tm][tn][0]);
        output[static_cast<uint64_t>(r0) * columns + c0 + 1] = FromFloat<T>(final_acc[tm][tn][1]);
      }
      if (r1 < rows && c0 + 1 < columns) {
        output[static_cast<uint64_t>(r1) * columns + c0] = FromFloat<T>(final_acc[tm][tn][2]);
        output[static_cast<uint64_t>(r1) * columns + c0 + 1] = FromFloat<T>(final_acc[tm][tn][3]);
      }
    }
  }
}

// High-bandwidth streaming FP8 GEMV for M=1 decode.
template <typename T, int32_t kRows, int32_t kIsAligned>
__global__ __launch_bounds__(256) void Fp8StreamGemvImpl(
    const T *const input, const uint8_t *const weight, const float *const scales,
    const int32_t inner, const int32_t columns, T *const output) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t column = blockIdx.x * 8 + warp;
  if (column >= columns) {
    return;
  }
  const int32_t blocks = inner / 128;
  const int32_t scale_row = column / 128;
  const uint8_t *const weight_row = weight + static_cast<uint64_t>(column) * inner;
  const int32_t block_lane = lane & 7;
  const int32_t warp_block = lane >> 3;
  float sums[kRows] = {};
  for (int32_t block = warp_block; block < blocks; block += 4) {
    const int32_t first = block * 128 + block_lane * 16;
    uint32_t weight_words[4];
    if constexpr (kIsAligned != 0) {
      const uint4 packed = matmul_kernel::LoadGemvWeight<true>(weight_row + first);
      weight_words[0] = packed.x;
      weight_words[1] = packed.y;
      weight_words[2] = packed.z;
      weight_words[3] = packed.w;
    } else {
      const uint8_t *const src = weight_row + first;
#pragma unroll
      for (int32_t v = 0; v < 4; ++v) {
        weight_words[v] = static_cast<uint32_t>(src[v * 4]) |
                          (static_cast<uint32_t>(src[v * 4 + 1]) << 8U) |
                          (static_cast<uint32_t>(src[v * 4 + 2]) << 16U) |
                          (static_cast<uint32_t>(src[v * 4 + 3]) << 24U);
      }
    }
    float w_vals[16];
#pragma unroll
    for (int32_t v = 0; v < 4; ++v) {
      DecodeFp8x4(weight_words[v], w_vals + v * 4);
    }
    const float w_scale = scales[static_cast<uint64_t>(scale_row) * blocks + block];
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      const T *const x_ptr = input + static_cast<uint64_t>(r) * inner + first;
      float block_dot = 0.0F;
      if constexpr (sizeof(T) == 2U) {
        const uint4 x_lo = *reinterpret_cast<const uint4 *>(x_ptr);
        const uint4 x_hi = *reinterpret_cast<const uint4 *>(x_ptr + 8);
        const T *const xv0 = reinterpret_cast<const T *>(&x_lo);
        const T *const xv1 = reinterpret_cast<const T *>(&x_hi);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          block_dot = fmaf(ToFloat(xv0[i]), w_vals[i], block_dot);
          block_dot = fmaf(ToFloat(xv1[i]), w_vals[i + 8], block_dot);
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
          block_dot = fmaf(ToFloat(x_ptr[i]), w_vals[i], block_dot);
        }
      }
      sums[r] = fmaf(block_dot, w_scale, sums[r]);
    }
  }
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const float total = WarpReduceSum(sums[r]);
    if (lane == 0) {
      output[static_cast<uint64_t>(r) * columns + column] = FromFloat<T>(total);
    }
  }
}

} // namespace fp8_gemm_kernel
} // namespace kernels
} // namespace omni_runtime

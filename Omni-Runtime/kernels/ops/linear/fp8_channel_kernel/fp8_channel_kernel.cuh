#pragma once

#include <cstdint>
#include <type_traits>

#include <kernels/common/cuda/cuda_primitives.cuh>
#include <kernels/common/cuda/kernel_type_utils.h>
#include <kernels/ops/linear/matmul_kernel/tensor_core.cuh>

namespace omni_runtime {
namespace kernels {
namespace fp8_channel_kernel {

using cuda_primitives::LoadStreamingU128;
using cuda_primitives::WarpReduceSumFull;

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
__device__ __forceinline__ void Copy16Async(uint8_t *const dst, const uint8_t *const src,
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

template <int32_t kIsAligned>
__device__ __forceinline__ void Load16Fp8AsFloat(const uint8_t *const ptr, float *const out) {
  uint32_t words[4];
  if constexpr (kIsAligned != 0) {
    const uint4 packed = LoadStreamingU128(ptr);
    words[0] = packed.x;
    words[1] = packed.y;
    words[2] = packed.z;
    words[3] = packed.w;
  } else {
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      words[i] = static_cast<uint32_t>(ptr[i * 4]) |
                 (static_cast<uint32_t>(ptr[i * 4 + 1]) << 8U) |
                 (static_cast<uint32_t>(ptr[i * 4 + 2]) << 16U) |
                 (static_cast<uint32_t>(ptr[i * 4 + 3]) << 24U);
    }
  }
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    DecodeFp8E4M3x4(words[i], out + i * 4);
  }
}

template <typename T>
__device__ __forceinline__ void Load16InputAsFloat(const T *const x_ptr, float *const x_vals) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if ((reinterpret_cast<uintptr_t>(x_ptr) & 15U) == 0U) {
      const uint4 v0 = *reinterpret_cast<const uint4 *>(x_ptr);
      const uint4 v1 = *reinterpret_cast<const uint4 *>(x_ptr + 8);
      const __nv_bfloat162 *const a = reinterpret_cast<const __nv_bfloat162 *>(&v0);
      const __nv_bfloat162 *const b = reinterpret_cast<const __nv_bfloat162 *>(&v1);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(a[i]);
        const float2 f1 = __bfloat1622float2(b[i]);
        x_vals[i * 2] = f0.x;
        x_vals[i * 2 + 1] = f0.y;
        x_vals[8 + i * 2] = f1.x;
        x_vals[8 + i * 2 + 1] = f1.y;
      }
      return;
    }
  } else if constexpr (std::is_same_v<T, __half>) {
    if ((reinterpret_cast<uintptr_t>(x_ptr) & 15U) == 0U) {
      const uint4 v0 = *reinterpret_cast<const uint4 *>(x_ptr);
      const uint4 v1 = *reinterpret_cast<const uint4 *>(x_ptr + 8);
      const __half2 *const a = reinterpret_cast<const __half2 *>(&v0);
      const __half2 *const b = reinterpret_cast<const __half2 *>(&v1);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 f0 = __half22float2(a[i]);
        const float2 f1 = __half22float2(b[i]);
        x_vals[i * 2] = f0.x;
        x_vals[i * 2 + 1] = f0.y;
        x_vals[8 + i * 2] = f1.x;
        x_vals[8 + i * 2 + 1] = f1.y;
      }
      return;
    }
  }
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    x_vals[i] = ToFloat(x_ptr[i]);
  }
}

// High-bandwidth multi-row per-channel FP8 streaming GEMV for M = 1..8.
// Weight scale is applied once per output channel after warp reduction.
// Grid: ((columns + 7) / 8, 1, 1), Block: (256, 1, 1).
template <typename T, int32_t kRows, int32_t kIsAligned>
__global__ __launch_bounds__(256) void Fp8ChannelStreamGemvImpl(
    const T *const __restrict__ input, const uint8_t *const __restrict__ weight,
    const float *const __restrict__ weight_scales, const int32_t inner, const int32_t columns,
    T *const __restrict__ output) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t column = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (column >= columns) {
    return;
  }
  const uint8_t *const w_row = weight + static_cast<uint64_t>(column) * inner;
  float sums[kRows] = {};
  if constexpr (kIsAligned != 0) {
    const int32_t start_k = lane * 16;
    if (start_k < inner) {
      uint4 cur_w = LoadStreamingU128(w_row + start_k);
      for (int32_t k = start_k; k < inner; k += 512) {
        uint4 next_w;
        if (k + 512 < inner) {
          next_w = LoadStreamingU128(w_row + k + 512);
        }
        float w_vals[16];
        DecodeFp8E4M3x4(cur_w.x, w_vals);
        DecodeFp8E4M3x4(cur_w.y, w_vals + 4);
        DecodeFp8E4M3x4(cur_w.z, w_vals + 8);
        DecodeFp8E4M3x4(cur_w.w, w_vals + 12);
#pragma unroll
        for (int32_t r = 0; r < kRows; ++r) {
          float x_vals[16];
          Load16InputAsFloat(input + static_cast<uint64_t>(r) * inner + k, x_vals);
#pragma unroll
          for (int32_t i = 0; i < 16; ++i) {
            sums[r] = fmaf(x_vals[i], w_vals[i], sums[r]);
          }
        }
        cur_w = next_w;
      }
    }
  } else {
    for (int32_t k = lane * 16; k < inner; k += 512) {
      float w_vals[16];
      Load16Fp8AsFloat<0>(w_row + k, w_vals);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        float x_vals[16];
        Load16InputAsFloat(input + static_cast<uint64_t>(r) * inner + k, x_vals);
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
          sums[r] = fmaf(x_vals[i], w_vals[i], sums[r]);
        }
      }
    }
  }
  const float w_scale = weight_scales[column];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const float total = WarpReduceSumFull(sums[r]) * w_scale;
    if (lane == 0) {
      output[static_cast<uint64_t>(r) * columns + column] = FromFloat<T>(total);
    }
  }
}

// Fused per-channel FP8 Gate + Up + SwiGLU for M = 1..8 (single pass over input activations).
// Grid: ((columns + 7) / 8, 1, 1), Block: (256, 1, 1).
template <typename T, int32_t kRows, int32_t kIsAligned>
__global__ __launch_bounds__(256) void Fp8ChannelGateUpSwiGluImpl(
    const T *const __restrict__ input, const uint8_t *const __restrict__ gate_weight,
    const float *const __restrict__ gate_scales, const uint8_t *const __restrict__ up_weight,
    const float *const __restrict__ up_scales, const int32_t inner, const int32_t columns,
    T *const __restrict__ output) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t column = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (column >= columns) {
    return;
  }
  const uint8_t *const g_row = gate_weight + static_cast<uint64_t>(column) * inner;
  const uint8_t *const u_row = up_weight + static_cast<uint64_t>(column) * inner;
  float gate_sums[kRows] = {};
  float up_sums[kRows] = {};
  if constexpr (kIsAligned != 0) {
    const int32_t start_k = lane * 16;
    if (start_k < inner) {
      uint4 cur_g = LoadStreamingU128(g_row + start_k);
      uint4 cur_u = LoadStreamingU128(u_row + start_k);
      for (int32_t k = start_k; k < inner; k += 512) {
        uint4 next_g;
        uint4 next_u;
        if (k + 512 < inner) {
          next_g = LoadStreamingU128(g_row + k + 512);
          next_u = LoadStreamingU128(u_row + k + 512);
        }
        float gw[16];
        float uw[16];
        DecodeFp8E4M3x4(cur_g.x, gw);
        DecodeFp8E4M3x4(cur_g.y, gw + 4);
        DecodeFp8E4M3x4(cur_g.z, gw + 8);
        DecodeFp8E4M3x4(cur_g.w, gw + 12);
        DecodeFp8E4M3x4(cur_u.x, uw);
        DecodeFp8E4M3x4(cur_u.y, uw + 4);
        DecodeFp8E4M3x4(cur_u.z, uw + 8);
        DecodeFp8E4M3x4(cur_u.w, uw + 12);
#pragma unroll
        for (int32_t r = 0; r < kRows; ++r) {
          float x_vals[16];
          Load16InputAsFloat(input + static_cast<uint64_t>(r) * inner + k, x_vals);
#pragma unroll
          for (int32_t i = 0; i < 16; ++i) {
            gate_sums[r] = fmaf(x_vals[i], gw[i], gate_sums[r]);
            up_sums[r] = fmaf(x_vals[i], uw[i], up_sums[r]);
          }
        }
        cur_g = next_g;
        cur_u = next_u;
      }
    }
  } else {
    for (int32_t k = lane * 16; k < inner; k += 512) {
      float gw[16];
      float uw[16];
      Load16Fp8AsFloat<0>(g_row + k, gw);
      Load16Fp8AsFloat<0>(u_row + k, uw);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        float x_vals[16];
        Load16InputAsFloat(input + static_cast<uint64_t>(r) * inner + k, x_vals);
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
          gate_sums[r] = fmaf(x_vals[i], gw[i], gate_sums[r]);
          up_sums[r] = fmaf(x_vals[i], uw[i], up_sums[r]);
        }
      }
    }
  }
  const float g_scale = gate_scales[column];
  const float u_scale = up_scales[column];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const float g = WarpReduceSumFull(gate_sums[r]) * g_scale;
    const float u = WarpReduceSumFull(up_sums[r]) * u_scale;
    if (lane == 0) {
      const float silu_g = __fdividef(g, 1.0F + __expf(-g));
      output[static_cast<uint64_t>(r) * columns + column] = FromFloat<T>(silu_g * u);
    }
  }
}

// Dynamic per-token FP8 E4M3FN activation quantization for M > 8 Tensor Core GEMM.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
template <typename T>
__global__ __launch_bounds__(256) void QuantizePerTokenFp8Impl(
    const T *const __restrict__ input, const int32_t inner, uint8_t *const __restrict__ output,
    float *const __restrict__ token_scales) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint64_t row_base = static_cast<uint64_t>(row) * inner;
  __shared__ float warp_max[8];

  float local_max = 1e-12F;
  for (int32_t idx = tid; idx < inner; idx += 256) {
    local_max = fmaxf(local_max, fabsf(ToFloat(input[row_base + idx])));
  }
  const float row_max = BlockReduceMax(local_max, warp_max);
  const float scale = row_max * (1.0F / 448.0F);
  const float inv_scale = __fdividef(1.0F, scale);
  if (tid == 0) {
    token_scales[row] = scale;
  }
  for (int32_t idx = tid; idx < inner; idx += 256) {
    output[row_base + idx] = QuantizeFp8E4M3(ToFloat(input[row_base + idx]) * inv_scale);
  }
}

// Native FP8xFP8 Tensor Core GEMM with per-token activation scale and per-channel weight scale.
// Zero per-K-block scale promotion inside the K loop: full FP32 accumulation across all K!
// Grid: ((columns + kBlockN - 1) / kBlockN, (rows + kBlockM - 1) / kBlockM, 1), Block: (128, 1, 1).
template <typename T, int32_t kIsAligned, int32_t kBlockM, int32_t kBlockN>
__global__ __launch_bounds__(128) void Fp8ChannelTensorGemmImpl(
    const uint8_t *const __restrict__ activation, const float *const __restrict__ token_scales,
    const uint8_t *const __restrict__ weight, const float *const __restrict__ weight_scales,
    const int32_t rows, const int32_t inner, const int32_t columns, T *const __restrict__ output) {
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

  const uint64_t tile_id = static_cast<uint64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  const int32_t row_start = static_cast<int32_t>(tile_id % gridDim.y) * kBlockM;
  const int32_t col_start = static_cast<int32_t>(tile_id / gridDim.y) * kBlockN;
  const int32_t blocks = inner >> 7;

  float acc[kWarpTilesM][kWarpTilesN][4] = {};

  const auto load_stage = [&](const int32_t stage, const int32_t k_block) {
    const int32_t k_offset = k_block << 7;
    const int32_t local_row_step = tid >> 3;
    const int32_t local_col_bytes = (tid & 7) << 4;
#pragma unroll
    for (int32_t row_off = 0; row_off < kBlockM; row_off += 16) {
      const int32_t r = row_off + local_row_step;
      const int32_t g_row = row_start + r;
      Copy16Async<1>(&smem_a[stage][r][local_col_bytes],
                     activation + static_cast<uint64_t>(g_row) * inner + k_offset + local_col_bytes,
                     g_row < rows);
    }
#pragma unroll
    for (int32_t col_off = 0; col_off < kBlockN; col_off += 16) {
      const int32_t c = col_off + local_row_step;
      const int32_t g_col = col_start + c;
      Copy16Async<kIsAligned>(&smem_b[stage][c][local_col_bytes],
                              weight + static_cast<uint64_t>(g_col) * inner + k_offset +
                                  local_col_bytes,
                              g_col < columns);
    }
    asm volatile("cp.async.commit_group;");
  };

  load_stage(0, 0);
  if (blocks > 1) {
    load_stage(1, 1);
  }

  for (int32_t k_block = 0; k_block < blocks; ++k_block) {
    const int32_t stage = k_block & 1;
    if (k_block + 1 < blocks) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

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
          Fp8Mma(a_frag[tm], b_frag, acc[tm][tn]);
        }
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
    const float a_s0 = r0 < rows ? token_scales[r0] : 0.0F;
    const float a_s1 = r1 < rows ? token_scales[r1] : 0.0F;
#pragma unroll
    for (int32_t tn = 0; tn < kWarpTilesN; ++tn) {
      const int32_t c0 = col_start + warp_col_base + tn * 8 + ((lane & 3) << 1);
      if (c0 < columns) {
        const float ws0 = weight_scales[c0];
        const float ws1 = (c0 + 1 < columns) ? weight_scales[c0 + 1] : 0.0F;
        if (r0 < rows) {
          output[static_cast<uint64_t>(r0) * columns + c0] = FromFloat<T>(acc[tm][tn][0] * a_s0 * ws0);
          if (c0 + 1 < columns) {
            output[static_cast<uint64_t>(r0) * columns + c0 + 1] =
                FromFloat<T>(acc[tm][tn][1] * a_s0 * ws1);
          }
        }
        if (r1 < rows) {
          output[static_cast<uint64_t>(r1) * columns + c0] = FromFloat<T>(acc[tm][tn][2] * a_s1 * ws0);
          if (c0 + 1 < columns) {
            output[static_cast<uint64_t>(r1) * columns + c0 + 1] =
                FromFloat<T>(acc[tm][tn][3] * a_s1 * ws1);
          }
        }
      }
    }
  }
}

// Generic fallback kernel for arbitrary inner/rows (when inner % 128 != 0 or pre-SM89).
// Grid: ((columns + 7) / 8, rows, 1), Block: (256, 1, 1).
template <typename T>
__global__ __launch_bounds__(256) void Fp8ChannelGenericImpl(
    const T *const __restrict__ input, const uint8_t *const __restrict__ weight,
    const float *const __restrict__ weight_scales, const int32_t rows, const int32_t inner,
    const int32_t columns, T *const __restrict__ output) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t column = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (column >= columns || row >= rows) {
    return;
  }
  const T *const x_row = input + static_cast<uint64_t>(row) * inner;
  const uint8_t *const w_row = weight + static_cast<uint64_t>(column) * inner;
  float sum = 0.0F;
  for (int32_t k = lane * 4; k < inner; k += 128) {
    if (k + 3 < inner) {
      const uint32_t packed = static_cast<uint32_t>(w_row[k]) |
                              (static_cast<uint32_t>(w_row[k + 1]) << 8U) |
                              (static_cast<uint32_t>(w_row[k + 2]) << 16U) |
                              (static_cast<uint32_t>(w_row[k + 3]) << 24U);
      float w_vals[4];
      DecodeFp8E4M3x4(packed, w_vals);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        sum = fmaf(ToFloat(x_row[k + i]), w_vals[i], sum);
      }
    } else {
      for (int32_t i = k; i < inner; ++i) {
        float w_vals[4];
        DecodeFp8E4M3x4(static_cast<uint32_t>(w_row[i]), w_vals);
        sum = fmaf(ToFloat(x_row[i]), w_vals[0], sum);
      }
    }
  }
  const float total = WarpReduceSumFull(sum) * weight_scales[column];
  if (lane == 0) {
    output[static_cast<uint64_t>(row) * columns + column] = FromFloat<T>(total);
  }
}

} // namespace fp8_channel_kernel
} // namespace kernels
} // namespace omni_runtime

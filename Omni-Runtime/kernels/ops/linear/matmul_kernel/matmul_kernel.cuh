#pragma once
#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace matmul_kernel {

constexpr int32_t kTile = 16;

template <typename T>
__global__ void LinearConvertOutputImpl(const float *const input, const uint64_t count,
                                        T *const output) {
  const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    output[index] = FromFloat<T>(input[index]);
  }
}

template <bool kStreaming>
__device__ __forceinline__ uint4 LoadGemvWeight(const void *const address) {
#if __CUDA_ARCH__ >= 1200
  if constexpr (kStreaming) {
    uint4 value;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(address));
    return value;
  }
#endif
  return *static_cast<const uint4 *>(address);
}

template <typename T, bool kVectorized, int32_t kInner, bool kStreaming>
__device__ __forceinline__ float GemvDot(const T *const input, const T *const weight,
                                         const int32_t inner, const int32_t lane) {
  constexpr int32_t kValues = 16 / sizeof(T);
  const int32_t count = kInner == 0 ? inner : kInner;
  float accumulators[kValues] = {};
  if constexpr (kVectorized) {
#pragma unroll 4
    for (int32_t column = lane * kValues; column < count; column += 32 * kValues) {
      const uint4 packed_input = *reinterpret_cast<const uint4 *>(input + column);
      const uint4 packed_weight = LoadGemvWeight<kStreaming>(weight + column);
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const __nv_bfloat162 *const in2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_input);
        const __nv_bfloat162 *const w2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_weight);
#pragma unroll
        for (int32_t pair = 0; pair < 4; ++pair) {
          const float2 xi = __bfloat1622float2(in2[pair]);
          const float2 wi = __bfloat1622float2(w2[pair]);
          accumulators[pair * 2] = fmaf(xi.x, wi.x, accumulators[pair * 2]);
          accumulators[pair * 2 + 1] = fmaf(xi.y, wi.y, accumulators[pair * 2 + 1]);
        }
      } else {
        const T *const inputs = reinterpret_cast<const T *>(&packed_input);
        const T *const weights = reinterpret_cast<const T *>(&packed_weight);
#pragma unroll
        for (int32_t item = 0; item < kValues; ++item) {
          accumulators[item] =
              fmaf(ToFloat(inputs[item]), ToFloat(weights[item]), accumulators[item]);
        }
      }
    }
  } else {
    for (int32_t column = lane; column < count; column += 32) {
      accumulators[0] = fmaf(ToFloat(input[column]), ToFloat(weight[column]), accumulators[0]);
    }
  }
  float sum = 0.0F;
#pragma unroll
  for (int32_t item = 0; item < kValues; ++item) {
    sum += accumulators[item];
  }
  return WarpReduceSum(sum);
}

template <typename T, bool kVectorized>
__global__ void LinearGemvImpl(const T *const input, const T *const weight, const int32_t inner,
                               const int32_t columns, T *const output) {
  const int32_t lane = threadIdx.x % 32;
  const int32_t row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= columns) {
    return;
  }
  const float sum = GemvDot<T, kVectorized, 0, kVectorized>(
      input, weight + static_cast<int64_t>(row) * inner, inner, lane);
  if (lane == 0) {
    output[row] = FromFloat<T>(sum);
  }
}

template <typename T, int32_t kRows>
__global__ __launch_bounds__(256) void MultiRowLinearGemvImpl(const T *const input,
                                                              const T *const weight,
                                                              const int32_t inner,
                                                              const int32_t columns,
                                                              T *const output) {
  constexpr int32_t kValues = 16 / sizeof(T);
  const int32_t lane = threadIdx.x % 32;
  const int32_t column = blockIdx.x * 8 + threadIdx.x / 32;
  if (column >= columns) {
    return;
  }
  const T *const weight_row = weight + static_cast<int64_t>(column) * inner;
  float sums[kRows] = {};
#pragma unroll 2
  for (int32_t offset = lane * kValues; offset < inner; offset += 32 * kValues) {
    const uint4 packed_weight = LoadGemvWeight<true>(weight_row + offset);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const __nv_bfloat162 *const w2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_weight);
      const float2 wf0 = __bfloat1622float2(w2[0]);
      const float2 wf1 = __bfloat1622float2(w2[1]);
      const float2 wf2 = __bfloat1622float2(w2[2]);
      const float2 wf3 = __bfloat1622float2(w2[3]);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const uint4 packed_input =
            *reinterpret_cast<const uint4 *>(input + static_cast<int64_t>(r) * inner + offset);
        const __nv_bfloat162 *const x2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_input);
        const float2 xf0 = __bfloat1622float2(x2[0]);
        const float2 xf1 = __bfloat1622float2(x2[1]);
        const float2 xf2 = __bfloat1622float2(x2[2]);
        const float2 xf3 = __bfloat1622float2(x2[3]);
        sums[r] = fmaf(xf0.x, wf0.x, sums[r]);
        sums[r] = fmaf(xf0.y, wf0.y, sums[r]);
        sums[r] = fmaf(xf1.x, wf1.x, sums[r]);
        sums[r] = fmaf(xf1.y, wf1.y, sums[r]);
        sums[r] = fmaf(xf2.x, wf2.x, sums[r]);
        sums[r] = fmaf(xf2.y, wf2.y, sums[r]);
        sums[r] = fmaf(xf3.x, wf3.x, sums[r]);
        sums[r] = fmaf(xf3.y, wf3.y, sums[r]);
      }
    } else {
      const T *const w_vals = reinterpret_cast<const T *>(&packed_weight);
      float wf[kValues];
#pragma unroll
      for (int32_t i = 0; i < kValues; ++i) {
        wf[i] = ToFloat(w_vals[i]);
      }
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const uint4 packed_input =
            *reinterpret_cast<const uint4 *>(input + static_cast<int64_t>(r) * inner + offset);
        const T *const x_vals = reinterpret_cast<const T *>(&packed_input);
#pragma unroll
        for (int32_t i = 0; i < kValues; ++i) {
          sums[r] = fmaf(ToFloat(x_vals[i]), wf[i], sums[r]);
        }
      }
    }
  }
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const float total = WarpReduceSum(sums[r]);
    if (lane == 0) {
      output[static_cast<int64_t>(r) * columns + column] = FromFloat<T>(total);
    }
  }
}

template <typename T, int32_t kRows>
__global__ __launch_bounds__(256) void MultiRowSmallNGemvImpl(const T *const input,
                                                              const T *const weight,
                                                              const int32_t inner,
                                                              const int32_t columns,
                                                              T *const output) {
  const int32_t column = static_cast<int32_t>(blockIdx.x);
  if (column >= columns) {
    return;
  }
  constexpr int32_t kValues = 16 / sizeof(T);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const T *const weight_row = weight + static_cast<int64_t>(column) * inner;
  float sums[kRows] = {};
#pragma unroll 2
  for (int32_t offset = tid * kValues; offset < inner; offset += 256 * kValues) {
    const uint4 packed_weight = LoadGemvWeight<true>(weight_row + offset);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const __nv_bfloat162 *const w2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_weight);
      const float2 wf0 = __bfloat1622float2(w2[0]);
      const float2 wf1 = __bfloat1622float2(w2[1]);
      const float2 wf2 = __bfloat1622float2(w2[2]);
      const float2 wf3 = __bfloat1622float2(w2[3]);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const uint4 packed_input =
            *reinterpret_cast<const uint4 *>(input + static_cast<int64_t>(r) * inner + offset);
        const __nv_bfloat162 *const x2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_input);
        const float2 xf0 = __bfloat1622float2(x2[0]);
        const float2 xf1 = __bfloat1622float2(x2[1]);
        const float2 xf2 = __bfloat1622float2(x2[2]);
        const float2 xf3 = __bfloat1622float2(x2[3]);
        sums[r] = fmaf(xf0.x, wf0.x, sums[r]);
        sums[r] = fmaf(xf0.y, wf0.y, sums[r]);
        sums[r] = fmaf(xf1.x, wf1.x, sums[r]);
        sums[r] = fmaf(xf1.y, wf1.y, sums[r]);
        sums[r] = fmaf(xf2.x, wf2.x, sums[r]);
        sums[r] = fmaf(xf2.y, wf2.y, sums[r]);
        sums[r] = fmaf(xf3.x, wf3.x, sums[r]);
        sums[r] = fmaf(xf3.y, wf3.y, sums[r]);
      }
    } else {
      const T *const w_vals = reinterpret_cast<const T *>(&packed_weight);
      float wf[kValues];
#pragma unroll
      for (int32_t i = 0; i < kValues; ++i) {
        wf[i] = ToFloat(w_vals[i]);
      }
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const uint4 packed_input =
            *reinterpret_cast<const uint4 *>(input + static_cast<int64_t>(r) * inner + offset);
        const T *const x_vals = reinterpret_cast<const T *>(&packed_input);
#pragma unroll
        for (int32_t i = 0; i < kValues; ++i) {
          sums[r] = fmaf(ToFloat(x_vals[i]), wf[i], sums[r]);
        }
      }
    }
  }
  __shared__ float warp_values[32];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const float total = BlockReduceSum(sums[r], warp_values);
    if (tid == 0) {
      output[static_cast<int64_t>(r) * columns + column] = FromFloat<T>(total);
    }
  }
}

template <typename T, int32_t kRows>
__global__ __launch_bounds__(256) void LinearGateUpSwiGluImpl(const T *const input,
                                                              const T *const gate_weight,
                                                              const T *const up_weight,
                                                              const int32_t inner,
                                                              const int32_t columns,
                                                              T *const output) {
  constexpr int32_t kValues = 16 / sizeof(T);
  const int32_t lane = threadIdx.x % 32;
  const int32_t column = blockIdx.x * 8 + threadIdx.x / 32;
  if (column >= columns) {
    return;
  }
  const T *const gate_row = gate_weight + static_cast<int64_t>(column) * inner;
  const T *const up_row = up_weight + static_cast<int64_t>(column) * inner;
  float gate_sums[kRows] = {};
  float up_sums[kRows] = {};
#pragma unroll 2
  for (int32_t offset = lane * kValues; offset < inner; offset += 32 * kValues) {
    const uint4 packed_gate = LoadGemvWeight<true>(gate_row + offset);
    const uint4 packed_up = LoadGemvWeight<true>(up_row + offset);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const __nv_bfloat162 *const g2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_gate);
      const __nv_bfloat162 *const u2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_up);
      const float2 gf0 = __bfloat1622float2(g2[0]);
      const float2 gf1 = __bfloat1622float2(g2[1]);
      const float2 gf2 = __bfloat1622float2(g2[2]);
      const float2 gf3 = __bfloat1622float2(g2[3]);
      const float2 uf0 = __bfloat1622float2(u2[0]);
      const float2 uf1 = __bfloat1622float2(u2[1]);
      const float2 uf2 = __bfloat1622float2(u2[2]);
      const float2 uf3 = __bfloat1622float2(u2[3]);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const uint4 packed_input =
            *reinterpret_cast<const uint4 *>(input + static_cast<int64_t>(r) * inner + offset);
        const __nv_bfloat162 *const x2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_input);
        const float2 xf0 = __bfloat1622float2(x2[0]);
        const float2 xf1 = __bfloat1622float2(x2[1]);
        const float2 xf2 = __bfloat1622float2(x2[2]);
        const float2 xf3 = __bfloat1622float2(x2[3]);
        gate_sums[r] = fmaf(xf0.x, gf0.x, gate_sums[r]);
        gate_sums[r] = fmaf(xf0.y, gf0.y, gate_sums[r]);
        gate_sums[r] = fmaf(xf1.x, gf1.x, gate_sums[r]);
        gate_sums[r] = fmaf(xf1.y, gf1.y, gate_sums[r]);
        gate_sums[r] = fmaf(xf2.x, gf2.x, gate_sums[r]);
        gate_sums[r] = fmaf(xf2.y, gf2.y, gate_sums[r]);
        gate_sums[r] = fmaf(xf3.x, gf3.x, gate_sums[r]);
        gate_sums[r] = fmaf(xf3.y, gf3.y, gate_sums[r]);
        up_sums[r] = fmaf(xf0.x, uf0.x, up_sums[r]);
        up_sums[r] = fmaf(xf0.y, uf0.y, up_sums[r]);
        up_sums[r] = fmaf(xf1.x, uf1.x, up_sums[r]);
        up_sums[r] = fmaf(xf1.y, uf1.y, up_sums[r]);
        up_sums[r] = fmaf(xf2.x, uf2.x, up_sums[r]);
        up_sums[r] = fmaf(xf2.y, uf2.y, up_sums[r]);
        up_sums[r] = fmaf(xf3.x, uf3.x, up_sums[r]);
        up_sums[r] = fmaf(xf3.y, uf3.y, up_sums[r]);
      }
    } else {
      const T *const g_vals = reinterpret_cast<const T *>(&packed_gate);
      const T *const u_vals = reinterpret_cast<const T *>(&packed_up);
      float gf[kValues];
      float uf[kValues];
#pragma unroll
      for (int32_t i = 0; i < kValues; ++i) {
        gf[i] = ToFloat(g_vals[i]);
        uf[i] = ToFloat(u_vals[i]);
      }
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const uint4 packed_input =
            *reinterpret_cast<const uint4 *>(input + static_cast<int64_t>(r) * inner + offset);
        const T *const x_vals = reinterpret_cast<const T *>(&packed_input);
#pragma unroll
        for (int32_t i = 0; i < kValues; ++i) {
          const float xf = ToFloat(x_vals[i]);
          gate_sums[r] = fmaf(xf, gf[i], gate_sums[r]);
          up_sums[r] = fmaf(xf, uf[i], up_sums[r]);
        }
      }
    }
  }
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const float g = WarpReduceSum(gate_sums[r]);
    const float u = WarpReduceSum(up_sums[r]);
    if (lane == 0) {
      const float silu_g = __fdividef(g, 1.0F + __expf(-g));
      output[static_cast<int64_t>(r) * columns + column] = FromFloat<T>(silu_g * u);
    }
  }
}

template <typename T, int32_t kInner>
__global__ __launch_bounds__(128) void BlackwellGemvImpl(const T *const input,
                                                         const T *const weight,
                                                         const int32_t columns, T *const output) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + (static_cast<int32_t>(threadIdx.x) >> 5);
  if (row >= columns) {
    return;
  }
  const float sum = GemvDot<T, true, kInner, true>(
      input, weight + static_cast<int64_t>(row) * kInner, kInner, lane);
  if (lane == 0) {
    output[row] = FromFloat<T>(sum);
  }
}

// High-occupancy GEMV for small output dimensions (columns <= 256, inner >= 2048):
// launches 1 full 256-thread block (8 warps) per output row to saturate SM120/SM121.
template <typename T, int32_t kInner>
__global__ __launch_bounds__(256) void BlackwellSmallNGemvImpl(const T *const input,
                                                               const T *const weight,
                                                               const int32_t columns,
                                                               T *const output) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= columns) {
    return;
  }
  constexpr int32_t kValues = 16 / sizeof(T);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const T *const weight_row = weight + static_cast<int64_t>(row) * kInner;
  float accumulators[kValues] = {};
#pragma unroll 4
  for (int32_t column = tid * kValues; column < kInner; column += 256 * kValues) {
    const uint4 packed_input = *reinterpret_cast<const uint4 *>(input + column);
    const uint4 packed_weight = LoadGemvWeight<true>(weight_row + column);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const __nv_bfloat162 *const in2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_input);
      const __nv_bfloat162 *const w2 = reinterpret_cast<const __nv_bfloat162 *>(&packed_weight);
#pragma unroll
      for (int32_t pair = 0; pair < 4; ++pair) {
        const float2 xi = __bfloat1622float2(in2[pair]);
        const float2 wi = __bfloat1622float2(w2[pair]);
        accumulators[pair * 2] = fmaf(xi.x, wi.x, accumulators[pair * 2]);
        accumulators[pair * 2 + 1] = fmaf(xi.y, wi.y, accumulators[pair * 2 + 1]);
      }
    } else {
      const T *const inputs = reinterpret_cast<const T *>(&packed_input);
      const T *const weights = reinterpret_cast<const T *>(&packed_weight);
#pragma unroll
      for (int32_t item = 0; item < kValues; ++item) {
        accumulators[item] =
            fmaf(ToFloat(inputs[item]), ToFloat(weights[item]), accumulators[item]);
      }
    }
  }
  float sum = 0.0F;
#pragma unroll
  for (int32_t item = 0; item < kValues; ++item) {
    sum += accumulators[item];
  }
  __shared__ float warp_values[32];
  sum = BlockReduceSum(sum, warp_values);
  if (tid == 0) {
    output[row] = FromFloat<T>(sum);
  }
}

template <typename T, bool kVectorized, int32_t kInner>
__global__ __launch_bounds__(256) void ParallelGemvImpl(
    const T *const input, const T *const first_weight, const int32_t first_columns,
    T *const first_output, const T *const second_weight, const int32_t second_columns,
    T *const second_output, const T *const third_weight, const int32_t third_columns,
    T *const third_output, const int32_t inner) {
  const int32_t first_blocks = first_columns / 8 + (first_columns % 8 != 0);
  const int32_t second_blocks = second_columns / 8 + (second_columns % 8 != 0);
  const bool is_first = blockIdx.x < first_blocks;
  const bool is_second = !is_first && blockIdx.x < first_blocks + second_blocks;
  const int32_t block = is_first    ? blockIdx.x
                        : is_second ? blockIdx.x - first_blocks
                                    : blockIdx.x - first_blocks - second_blocks;
  const T *const weight = is_first ? first_weight : is_second ? second_weight : third_weight;
  T *const output = is_first ? first_output : is_second ? second_output : third_output;
  const int32_t columns = is_first ? first_columns : is_second ? second_columns : third_columns;
  const int32_t row = block * 8 + threadIdx.x / 32;
  if (row >= columns) {
    return;
  }
  const int32_t lane = threadIdx.x % 32;
  const T *const neuron = weight + static_cast<int64_t>(row) * inner;
  float sum = 0.0F;
  if constexpr (kInner != 0) {
    sum = columns <= 12288 ? GemvDot<T, true, kInner, true>(input, neuron, inner, lane)
                           : GemvDot<T, true, 0, false>(input, neuron, inner, lane);
  } else {
    sum = GemvDot<T, kVectorized, 0, false>(input, neuron, inner, lane);
  }
  if (lane == 0) {
    output[row] = FromFloat<T>(sum);
  }
}

template <typename T, bool kTransposed, int32_t kColumns>
__device__ void RunMatmul(const T *const lhs, const T *const rhs, const int32_t rows,
                          const int32_t inner, const int32_t columns, T *const output) {
  constexpr int32_t kOutputs = kColumns / kTile;
  __shared__ float lhs_tile[kTile][kTile + 1];
  __shared__ float rhs_tile[kTile][kColumns + 1];
  const int32_t row = static_cast<int32_t>(blockIdx.y) * kTile + threadIdx.y;
  const int32_t first_column = static_cast<int32_t>(blockIdx.x) * kColumns + threadIdx.x;
  float accumulators[kOutputs] = {};
  for (int32_t tile_offset = 0; tile_offset < inner; tile_offset += kTile) {
    const int32_t lhs_column = tile_offset + threadIdx.x;
    const int32_t rhs_row = tile_offset + threadIdx.y;
    lhs_tile[threadIdx.y][threadIdx.x] =
        row < rows && lhs_column < inner
            ? ToFloat(lhs[static_cast<int64_t>(row) * inner + lhs_column])
            : 0.0f;
#pragma unroll
    for (int32_t item = 0; item < kOutputs; ++item) {
      const int32_t column = first_column + item * kTile;
      const int64_t offset = kTransposed ? static_cast<int64_t>(column) * inner + rhs_row
                                         : static_cast<int64_t>(rhs_row) * columns + column;
      rhs_tile[threadIdx.y][threadIdx.x + item * kTile] =
          rhs_row < inner && column < columns ? ToFloat(rhs[offset]) : 0.0F;
    }
    __syncthreads();
#pragma unroll
    for (int32_t index = 0; index < kTile; ++index) {
#pragma unroll
      for (int32_t item = 0; item < kOutputs; ++item) {
        accumulators[item] = fmaf(lhs_tile[threadIdx.y][index],
                                  rhs_tile[index][threadIdx.x + item * kTile], accumulators[item]);
      }
    }
    __syncthreads();
  }
  if (row < rows) {
#pragma unroll
    for (int32_t item = 0; item < kOutputs; ++item) {
      const int32_t column = first_column + item * kTile;
      if (column < columns) {
        output[static_cast<int64_t>(row) * columns + column] = FromFloat<T>(accumulators[item]);
      }
    }
  }
}

template <typename T, int32_t kColumns>
__global__ void MatmulImpl(const T *const __restrict__ lhs, const T *const __restrict__ rhs,
                           const int32_t rows, const int32_t inner, const int32_t columns,
                           T *const __restrict__ output) {
  RunMatmul<T, false, kColumns>(lhs, rhs, rows, inner, columns, output);
}

template <typename T, int32_t kColumns>
__global__ void LinearMatmulImpl(const T *const __restrict__ lhs, const T *const __restrict__ rhs,
                                 const int32_t rows, const int32_t inner, const int32_t columns,
                                 T *const __restrict__ output) {
  RunMatmul<T, true, kColumns>(lhs, rhs, rows, inner, columns, output);
}

} // namespace matmul_kernel
} // namespace kernels
} // namespace omni_runtime

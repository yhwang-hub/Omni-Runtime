#pragma once
#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace hyper_connection_kernel {

template <typename T>
__global__ void HyperConnectionExpandImpl(const T *const __restrict__ input,
                                          const int32_t token_count, const int32_t hc_count,
                                          const int32_t hidden_size, T *const __restrict__ output) {
  const uint64_t total = static_cast<uint64_t>(token_count) * hc_count * hidden_size;
  const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const int32_t hidden = static_cast<int32_t>(index % static_cast<uint64_t>(hidden_size));
  const int32_t token =
      static_cast<int32_t>(index / (static_cast<uint64_t>(hc_count) * hidden_size));
  output[index] = input[static_cast<uint64_t>(token) * hidden_size + hidden];
}

// Per-branch grouped RMSNorm: each (row, group) computes its own variance over group_size
// elements and applies the pre-shifted Gemma weight (weight already has +1.0 folded in GGUF).
template <typename T>
__global__ void GroupedRmsNormImpl(const T *const __restrict__ input,
                                   const float *const __restrict__ weight, const int32_t rows,
                                   const int32_t groups, const int32_t group_size,
                                   const float epsilon, T *const __restrict__ output) {
  const int32_t block_row = static_cast<int32_t>(blockIdx.x);
  if (block_row >= rows * groups) {
    return;
  }
  const int32_t group = block_row % groups;
  const uint64_t base = static_cast<uint64_t>(block_row) * group_size;
  const int32_t weight_base = group * group_size;
  float square_sum = 0.0f;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < group_size;
       d += static_cast<int32_t>(blockDim.x)) {
    const float value = ToFloat(input[base + d]);
    square_sum = fmaf(value, value, square_sum);
  }
  __shared__ float warp_values[32];
  square_sum = BlockReduceSum(square_sum, warp_values);
  const float inverse_rms = rsqrtf(square_sum / static_cast<float>(group_size) + epsilon);
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < group_size;
       d += static_cast<int32_t>(blockDim.x)) {
    const float normalized = ToFloat(input[base + d]) * inverse_rms * weight[weight_base + d];
    output[base + d] = FromFloat<T>(normalized);
  }
}

template <typename T>
__global__ void HyperConnectionSiluScaleImpl(const T *const __restrict__ input,
                                             const uint64_t element_count, const float scale,
                                             T *const __restrict__ output) {
  const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_count) {
    return;
  }
  const float scaled = ToFloat(input[index]) * scale;
  const float activated = scaled / (1.0f + __expf(-scaled));
  output[index] = FromFloat<T>(activated);
}

// Fused sigmoid gating and mean reduction across the hc_count hyper-connection streams:
// output[t, d] = (1 / hc_count) * sum_{c=0..hc-1} sigmoid(weights[t, c, d]) * normed[t, c, d].
template <typename T>
__global__ void HyperConnectionMixReduceImpl(const T *const __restrict__ normed,
                                             const T *const __restrict__ weights,
                                             const int32_t token_count, const int32_t hc_count,
                                             const int32_t hidden_size,
                                             T *const __restrict__ output) {
  const uint64_t total = static_cast<uint64_t>(token_count) * hidden_size;
  const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const int32_t token = static_cast<int32_t>(index / static_cast<uint64_t>(hidden_size));
  const int32_t d = static_cast<int32_t>(index % static_cast<uint64_t>(hidden_size));
  const uint64_t row_base = static_cast<uint64_t>(token) * hc_count * hidden_size + d;
  float sum = 0.0f;
  for (int32_t c = 0; c < hc_count; ++c) {
    const uint64_t offset = row_base + static_cast<uint64_t>(c) * hidden_size;
    const float gate = 1.0f / (1.0f + __expf(-ToFloat(weights[offset])));
    sum = fmaf(gate, ToFloat(normed[offset]), sum);
  }
  output[index] = FromFloat<T>(sum / static_cast<float>(hc_count));
}

// Fused gated residual injection across hc_count streams:
// output[t, c, d] = residual[t, c, d] + block_output[t, d] * (2 * sigmoid(inject[t, c] / hc_count)).
template <typename T>
__global__ void HyperConnectionCombineImpl(const T *const __restrict__ residual,
                                           const T *const __restrict__ block_output,
                                           const T *const __restrict__ inject,
                                           const int32_t token_count, const int32_t hc_count,
                                           const int32_t hidden_size,
                                           T *const __restrict__ output) {
  const uint64_t total = static_cast<uint64_t>(token_count) * hc_count * hidden_size;
  const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const int32_t d = static_cast<int32_t>(index % static_cast<uint64_t>(hidden_size));
  const uint64_t stream_row = index / static_cast<uint64_t>(hidden_size);
  const int32_t token = static_cast<int32_t>(stream_row / static_cast<uint64_t>(hc_count));
  const float scaled = ToFloat(inject[stream_row]) / static_cast<float>(hc_count);
  const float weight = 2.0f / (1.0f + __expf(-scaled));
  const float block_val = ToFloat(block_output[static_cast<uint64_t>(token) * hidden_size + d]);
  output[index] = FromFloat<T>(fmaf(block_val, weight, ToFloat(residual[index])));
}

__device__ __forceinline__ uint4 LoadHcStreamingU128(const void *const address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint4 value;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(address));
  return value;
#else
  return *static_cast<const uint4 *>(address);
#endif
}

// Fused single-token Linear(hc_normed -> hc_down) + SiLU(x * scale_factor).
// Grid: (columns, 1, 1), Block: (256, 1, 1).
template <typename T>
__global__ __launch_bounds__(256) void FusedHcDownSiluImpl(
    const T *const __restrict__ input, const T *const __restrict__ weight, const int32_t inner,
    const int32_t columns, const float scale_factor, T *const __restrict__ output) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= columns) {
    return;
  }
  constexpr int32_t kValues = 16 / sizeof(T);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const T *const w_row = weight + static_cast<int64_t>(row) * inner;
  float accum[kValues] = {};
#pragma unroll 4
  for (int32_t col = tid * kValues; col < inner; col += 256 * kValues) {
    const uint4 p_in = *reinterpret_cast<const uint4 *>(input + col);
    const uint4 p_w = LoadHcStreamingU128(w_row + col);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const __nv_bfloat162 *const in2 = reinterpret_cast<const __nv_bfloat162 *>(&p_in);
      const __nv_bfloat162 *const w2 = reinterpret_cast<const __nv_bfloat162 *>(&p_w);
#pragma unroll
      for (int32_t pair = 0; pair < 4; ++pair) {
        const float2 xi = __bfloat1622float2(in2[pair]);
        const float2 wi = __bfloat1622float2(w2[pair]);
        accum[pair * 2] = fmaf(xi.x, wi.x, accum[pair * 2]);
        accum[pair * 2 + 1] = fmaf(xi.y, wi.y, accum[pair * 2 + 1]);
      }
    } else {
      const T *const iv = reinterpret_cast<const T *>(&p_in);
      const T *const wv = reinterpret_cast<const T *>(&p_w);
#pragma unroll
      for (int32_t i = 0; i < kValues; ++i) {
        accum[i] = fmaf(ToFloat(iv[i]), ToFloat(wv[i]), accum[i]);
      }
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < kValues; ++i) {
    sum += accum[i];
  }
  __shared__ float warp_values[32];
  sum = BlockReduceSum(sum, warp_values);
  if (tid == 0) {
    const float scaled = sum * scale_factor;
    output[row] = FromFloat<T>(__fdividef(scaled, 1.0f + __expf(-scaled)));
  }
}

// Fused single-token Linear(hc_down -> hc_up) + sigmoid + mean reduction across hc_count streams.
// Eliminates writing/reading the 8192-dim hc_up buffer completely.
// Grid: ((hidden_size + 7) / 8, 1, 1), Block: (32, 8, 1).
template <typename T>
__global__ __launch_bounds__(256) void FusedHcUpMixReduceImpl(
    const T *const __restrict__ hc_down, const T *const __restrict__ up_weight,
    const T *const __restrict__ hc_normed, const int32_t lowrank, const int32_t hc_count,
    const int32_t hidden_size, T *const __restrict__ output) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = static_cast<int32_t>(threadIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
  if (d >= hidden_size) {
    return;
  }
  constexpr int32_t kValues = 16 / sizeof(T);
  float mix_sum = 0.0f;
  for (int32_t c = 0; c < hc_count; ++c) {
    const int32_t up_row = c * hidden_size + d;
    const T *const w_row = up_weight + static_cast<int64_t>(up_row) * lowrank;
    float accum[kValues] = {};
    for (int32_t col = lane * kValues; col < lowrank; col += 32 * kValues) {
      const uint4 p_in = *reinterpret_cast<const uint4 *>(hc_down + col);
      const uint4 p_w = LoadHcStreamingU128(w_row + col);
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const __nv_bfloat162 *const in2 = reinterpret_cast<const __nv_bfloat162 *>(&p_in);
        const __nv_bfloat162 *const w2 = reinterpret_cast<const __nv_bfloat162 *>(&p_w);
#pragma unroll
        for (int32_t pair = 0; pair < 4; ++pair) {
          const float2 xi = __bfloat1622float2(in2[pair]);
          const float2 wi = __bfloat1622float2(w2[pair]);
          accum[pair * 2] = fmaf(xi.x, wi.x, accum[pair * 2]);
          accum[pair * 2 + 1] = fmaf(xi.y, wi.y, accum[pair * 2 + 1]);
        }
      } else {
        const T *const iv = reinterpret_cast<const T *>(&p_in);
        const T *const wv = reinterpret_cast<const T *>(&p_w);
#pragma unroll
        for (int32_t i = 0; i < kValues; ++i) {
          accum[i] = fmaf(ToFloat(iv[i]), ToFloat(wv[i]), accum[i]);
        }
      }
    }
    float dot = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < kValues; ++i) {
      dot += accum[i];
    }
    dot = WarpReduceSum(dot);
    if (lane == 0) {
      const float gate = __fdividef(1.0f, 1.0f + __expf(-dot));
      mix_sum = fmaf(gate, ToFloat(hc_normed[up_row]), mix_sum);
    }
  }
  if (lane == 0) {
    output[d] = FromFloat<T>(mix_sum / static_cast<float>(hc_count));
  }
}

// Vectorized 128-bit grouped RMSNorm for aligned group sizes.
template <typename T>
__global__ __launch_bounds__(256) void GroupedRmsNormVecImpl(
    const T *const __restrict__ input, const float *const __restrict__ weight, const int32_t rows,
    const int32_t groups, const int32_t group_size, const float epsilon,
    T *const __restrict__ output) {
  const int32_t block_row = static_cast<int32_t>(blockIdx.x);
  if (block_row >= rows * groups) {
    return;
  }
  const int32_t group = block_row % groups;
  const uint64_t base = static_cast<uint64_t>(block_row) * group_size;
  const int32_t weight_base = group * group_size;
  constexpr int32_t kValues = 16 / sizeof(T);
  float square_sum = 0.0f;
  for (int32_t d = static_cast<int32_t>(threadIdx.x) * kValues; d < group_size;
       d += static_cast<int32_t>(blockDim.x) * kValues) {
    const uint4 packed = *reinterpret_cast<const uint4 *>(input + base + d);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const __nv_bfloat162 *const p2 = reinterpret_cast<const __nv_bfloat162 *>(&packed);
#pragma unroll
      for (int32_t pair = 0; pair < 4; ++pair) {
        const float2 f = __bfloat1622float2(p2[pair]);
        square_sum = fmaf(f.x, f.x, square_sum);
        square_sum = fmaf(f.y, f.y, square_sum);
      }
    } else {
      const T *const vals = reinterpret_cast<const T *>(&packed);
#pragma unroll
      for (int32_t i = 0; i < kValues; ++i) {
        const float v = ToFloat(vals[i]);
        square_sum = fmaf(v, v, square_sum);
      }
    }
  }
  __shared__ float warp_values[32];
  square_sum = BlockReduceSum(square_sum, warp_values);
  const float inverse_rms = rsqrtf(square_sum / static_cast<float>(group_size) + epsilon);
  for (int32_t d = static_cast<int32_t>(threadIdx.x) * kValues; d < group_size;
       d += static_cast<int32_t>(blockDim.x) * kValues) {
    const uint4 packed = *reinterpret_cast<const uint4 *>(input + base + d);
    const float4 w0 = *reinterpret_cast<const float4 *>(weight + weight_base + d);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const float4 w1 = *reinterpret_cast<const float4 *>(weight + weight_base + d + 4);
      const __nv_bfloat162 *const p2 = reinterpret_cast<const __nv_bfloat162 *>(&packed);
      uint4 out_packed;
      __nv_bfloat162 *const o2 = reinterpret_cast<__nv_bfloat162 *>(&out_packed);
      const float2 f0 = __bfloat1622float2(p2[0]);
      const float2 f1 = __bfloat1622float2(p2[1]);
      const float2 f2 = __bfloat1622float2(p2[2]);
      const float2 f3 = __bfloat1622float2(p2[3]);
      o2[0] = __floats2bfloat162_rn(f0.x * inverse_rms * w0.x, f0.y * inverse_rms * w0.y);
      o2[1] = __floats2bfloat162_rn(f1.x * inverse_rms * w0.z, f1.y * inverse_rms * w0.w);
      o2[2] = __floats2bfloat162_rn(f2.x * inverse_rms * w1.x, f2.y * inverse_rms * w1.y);
      o2[3] = __floats2bfloat162_rn(f3.x * inverse_rms * w1.z, f3.y * inverse_rms * w1.w);
      *reinterpret_cast<uint4 *>(output + base + d) = out_packed;
    } else {
      const T *const vals = reinterpret_cast<const T *>(&packed);
      for (int32_t i = 0; i < kValues; ++i) {
        output[base + d + i] =
            FromFloat<T>(ToFloat(vals[i]) * inverse_rms * weight[weight_base + d + i]);
      }
    }
  }
}

} // namespace hyper_connection_kernel
} // namespace kernels
} // namespace omni_runtime

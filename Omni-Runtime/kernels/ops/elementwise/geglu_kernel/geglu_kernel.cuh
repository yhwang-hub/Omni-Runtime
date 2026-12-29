#pragma once
#include <cstdint>
#include <type_traits>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace geglu_kernel {

// PyTorch / Gemma approximate GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
__device__ __forceinline__ float GeluTanh(const float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCubicCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * fmaf(kCubicCoeff, x * x * x, x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

template <typename T>
__global__ void GegluImpl(const T *const __restrict__ gate, const T *const __restrict__ up,
                          const uint64_t element_count, T *const __restrict__ output) {
  uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (; index < element_count; index += stride) {
    output[index] = FromFloat<T>(GeluTanh(ToFloat(gate[index])) * ToFloat(up[index]));
  }
}

// 128-bit vectorized GeGLU for 16-byte aligned BF16/FP16/FP32 buffers (8x 16-bit or 4x 32-bit
// elements per thread) to saturate GB10 memory bandwidth across Gemma VLM and Action Expert MLPs.
template <typename T>
__global__ void GegluVectorizedImpl(const T *const __restrict__ gate,
                                    const T *const __restrict__ up, const uint64_t element_count,
                                    T *const __restrict__ output) {
  constexpr uint64_t kElementsPerVec = 16U / sizeof(T);
  const uint64_t vec_count = element_count / kElementsPerVec;
  uint64_t vec_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint4 *const __restrict__ gate_vec = reinterpret_cast<const uint4 *>(gate);
  const uint4 *const __restrict__ up_vec = reinterpret_cast<const uint4 *>(up);
  uint4 *const __restrict__ output_vec = reinterpret_cast<uint4 *>(output);

  for (; vec_index < vec_count; vec_index += stride) {
    const uint4 gate_packed = gate_vec[vec_index];
    const uint4 up_packed = up_vec[vec_index];
    uint4 result;
    if constexpr (std::is_same_v<T, float>) {
      result.x = __float_as_uint(GeluTanh(__uint_as_float(gate_packed.x)) *
                                 __uint_as_float(up_packed.x));
      result.y = __float_as_uint(GeluTanh(__uint_as_float(gate_packed.y)) *
                                 __uint_as_float(up_packed.y));
      result.z = __float_as_uint(GeluTanh(__uint_as_float(gate_packed.z)) *
                                 __uint_as_float(up_packed.z));
      result.w = __float_as_uint(GeluTanh(__uint_as_float(gate_packed.w)) *
                                 __uint_as_float(up_packed.w));
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const uint32_t g_words[4] = {gate_packed.x, gate_packed.y, gate_packed.z, gate_packed.w};
      const uint32_t u_words[4] = {up_packed.x, up_packed.y, up_packed.z, up_packed.w};
      uint32_t out_words[4];
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const __nv_bfloat162 g_pair = *reinterpret_cast<const __nv_bfloat162 *>(&g_words[i]);
        const __nv_bfloat162 u_pair = *reinterpret_cast<const __nv_bfloat162 *>(&u_words[i]);
        const float2 g_f = __bfloat1622float2(g_pair);
        const float2 u_f = __bfloat1622float2(u_pair);
        const __nv_bfloat162 activated =
            __floats2bfloat162_rn(GeluTanh(g_f.x) * u_f.x, GeluTanh(g_f.y) * u_f.y);
        out_words[i] = *reinterpret_cast<const uint32_t *>(&activated);
      }
      result = make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    } else {
      const uint32_t g_words[4] = {gate_packed.x, gate_packed.y, gate_packed.z, gate_packed.w};
      const uint32_t u_words[4] = {up_packed.x, up_packed.y, up_packed.z, up_packed.w};
      uint32_t out_words[4];
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const __half2 g_pair = *reinterpret_cast<const __half2 *>(&g_words[i]);
        const __half2 u_pair = *reinterpret_cast<const __half2 *>(&u_words[i]);
        const float2 g_f = __half22float2(g_pair);
        const float2 u_f = __half22float2(u_pair);
        const __half2 activated =
            __floats2half2_rn(GeluTanh(g_f.x) * u_f.x, GeluTanh(g_f.y) * u_f.y);
        out_words[i] = *reinterpret_cast<const uint32_t *>(&activated);
      }
      result = make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    }
    output_vec[vec_index] = result;
  }

  const uint64_t tail_base = vec_count * kElementsPerVec;
  for (uint64_t index = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < element_count; index += stride) {
    output[index] = FromFloat<T>(GeluTanh(ToFloat(gate[index])) * ToFloat(up[index]));
  }
}

} // namespace geglu_kernel
} // namespace kernels
} // namespace omni_runtime

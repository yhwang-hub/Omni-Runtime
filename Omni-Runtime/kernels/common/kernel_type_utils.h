#pragma once

#include <cfloat>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace omni_runtime {
namespace kernels {

template <typename T> __device__ __host__ inline float ToFloat(const T value) {
  return static_cast<float>(value);
}

template <> __device__ __host__ inline float ToFloat<__half>(const __half value) {
  return __half2float(value);
}

template <> __device__ __host__ inline float ToFloat<__nv_bfloat16>(const __nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T> __device__ __host__ inline T FromFloat(const float value) {
  return static_cast<T>(value);
}

template <> __device__ __host__ inline __half FromFloat<__half>(const float value) {
  return __float2half_rn(value);
}

template <> __device__ __host__ inline __nv_bfloat16 FromFloat<__nv_bfloat16>(const float value) {
  return __float2bfloat16_rn(value);
}

#if defined(__CUDACC__)
__device__ inline float WarpReduceSum(float value) {
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffU, value, offset);
  }
  return value;
}

__device__ inline float WarpReduceMax(float value) {
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down_sync(0xffffffffU, value, offset));
  }
  return value;
}

__device__ inline float BlockReduceSum(float value, float *const warp_values) {
  value = WarpReduceSum(value);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  if (lane == 0) {
    warp_values[warp] = value;
  }
  __syncthreads();
  value = threadIdx.x < (blockDim.x + 31) / 32 ? warp_values[lane] : 0.0f;
  if (warp == 0) {
    value = WarpReduceSum(value);
  }
  if (threadIdx.x == 0) {
    warp_values[0] = value;
  }
  __syncthreads();
  const float result = warp_values[0];
  __syncthreads();
  return result;
}

__device__ inline float BlockReduceMax(float value, float *const warp_values) {
  value = WarpReduceMax(value);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  if (lane == 0) {
    warp_values[warp] = value;
  }
  __syncthreads();
  value = threadIdx.x < (blockDim.x + 31) / 32 ? warp_values[lane] : -FLT_MAX;
  if (warp == 0) {
    value = WarpReduceMax(value);
  }
  if (threadIdx.x == 0) {
    warp_values[0] = value;
  }
  __syncthreads();
  const float result = warp_values[0];
  __syncthreads();
  return result;
}

__device__ __forceinline__ uint8_t QuantizeFp8E4M3(const float value) {
  uint16_t packed = 0U;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(value), "f"(0.0F));
  return static_cast<uint8_t>(packed);
}

__device__ __forceinline__ void DecodeFp8E4M3x4(const uint32_t packed, float *const out) {
#if __CUDA_ARCH__ >= 890
  uint32_t lo_h2 = 0U;
  uint32_t hi_h2 = 0U;
  const uint16_t lo_e4m3 = static_cast<uint16_t>(packed & 0xFFFFU);
  const uint16_t hi_e4m3 = static_cast<uint16_t>(packed >> 16U);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lo_h2) : "h"(lo_e4m3));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hi_h2) : "h"(hi_e4m3));
  const __half2 h0 = *reinterpret_cast<const __half2 *>(&lo_h2);
  const __half2 h1 = *reinterpret_cast<const __half2 *>(&hi_h2);
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
#else
#pragma unroll
  for (int32_t part = 0; part < 4; ++part) {
    const uint8_t code = static_cast<uint8_t>((packed >> (part * 8)) & 0xFFU);
    const uint32_t magnitude = code & 127U;
    const uint32_t exponent = magnitude >> 3U;
    const uint32_t mantissa = magnitude & 7U;
    const int32_t integer =
        exponent == 0U ? static_cast<int32_t>(mantissa)
                       : static_cast<int32_t>((8U + mantissa) << (exponent - 1U));
    const float val =
        static_cast<float>((code & 128U) != 0U ? -integer : integer) * (1.0F / 512.0F);
    out[part] = magnitude == 127U ? nanf("") : val;
  }
#endif
}
#endif

} // namespace kernels
} // namespace omni_runtime

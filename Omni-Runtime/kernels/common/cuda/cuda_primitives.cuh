#pragma once

#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace cuda_primitives {

// Full-warp butterfly reduction returning the sum to every lane in the warp.
__device__ __forceinline__ float WarpReduceSumFull(float value) {
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xFFFFFFFFU, value, offset);
  }
  return value;
}

// Coalesced 128-bit weight streaming load bypassing L1 with 256B L2 prefetch on SM120+.
__device__ __forceinline__ uint4 LoadStreamingU128(const void *const address) {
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

// 32-bit weight streaming load bypassing L1 on SM120+.
__device__ __forceinline__ uint32_t LoadStreamingU32(const void *const address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t value = 0U;
  asm volatile("ld.global.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(value) : "l"(address));
  return value;
#else
  return *static_cast<const uint32_t *>(address);
#endif
}

// Register-only NVFP4 E2M1 nibble decode (2x value to eliminate LUT Local Memory spills).
// E2M1 2x magnitude table: {0, 1, 2, 3, 4, 6, 8, 12} packed in 32-bit immediate 0xC8643210U.
__device__ __forceinline__ float DecodeFp4E2M1Double(const uint32_t nibble) {
  const int32_t magnitude = (0xC8643210U >> ((nibble & 7U) * 4U)) & 15U;
  return static_cast<float>((nibble & 8U) != 0U ? -magnitude : magnitude);
}

// Hardware-accelerated FP8 E4M3FN block scale decode (pre-halved to pair with DecodeFp4E2M1Double).
__device__ __forceinline__ float DecodeFp8E4M3ScaleHalf(const uint32_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if (code < 127U) {
    uint32_t packed = 0U;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(packed) : "h"(static_cast<uint16_t>(code)));
    return __half2float(__ushort_as_half(static_cast<uint16_t>(packed))) * 0.5F;
  }
#endif
  const uint32_t exponent = (code >> 3U) & 15U;
  const uint32_t mantissa = code & 7U;
  return (code == 0U || code == 127U)
             ? 0.0F
             : (exponent == 0U
                    ? static_cast<float>(mantissa) * 0.0009765625F
                    : __uint_as_float(((exponent + 119U) << 23U) | (mantissa << 20U)));
}

} // namespace cuda_primitives
} // namespace kernels
} // namespace omni_runtime

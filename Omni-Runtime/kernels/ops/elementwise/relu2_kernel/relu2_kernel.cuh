#pragma once
#include <cstdint>
#include <type_traits>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace relu2_kernel {

__device__ __forceinline__ float SquaredRelu(const float value) {
  const float positive = fmaxf(value, 0.0f);
  return positive * positive;
}

template <typename T>
__global__ void Relu2Impl(const T *const __restrict__ input, const uint64_t element_count,
                          T *const __restrict__ output) {
  uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (; index < element_count; index += stride) {
    output[index] = FromFloat<T>(SquaredRelu(ToFloat(input[index])));
  }
}

// 128-bit vectorized Squared ReLU for aligned BF16/FP16/FP32 buffers (8x 16-bit or 4x 32-bit
// elements per thread) to saturate GB10 memory bandwidth across VLM and Expert MLP layers.
template <typename T>
__global__ void Relu2VectorizedImpl(const T *const __restrict__ input, const uint64_t element_count,
                                    T *const __restrict__ output) {
  constexpr uint64_t kElementsPerVec = 16U / sizeof(T);
  const uint64_t vec_count = element_count / kElementsPerVec;
  uint64_t vec_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint4 *const __restrict__ input_vec = reinterpret_cast<const uint4 *>(input);
  uint4 *const __restrict__ output_vec = reinterpret_cast<uint4 *>(output);

  for (; vec_index < vec_count; vec_index += stride) {
    const uint4 packed = input_vec[vec_index];
    uint4 result;
    if constexpr (std::is_same_v<T, float>) {
      result.x = __float_as_uint(SquaredRelu(__uint_as_float(packed.x)));
      result.y = __float_as_uint(SquaredRelu(__uint_as_float(packed.y)));
      result.z = __float_as_uint(SquaredRelu(__uint_as_float(packed.z)));
      result.w = __float_as_uint(SquaredRelu(__uint_as_float(packed.w)));
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
      uint32_t out_words[4];
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162 *>(&words[i]);
        const float2 floats = __bfloat1622float2(pair);
        const __nv_bfloat162 activated =
            __floats2bfloat162_rn(SquaredRelu(floats.x), SquaredRelu(floats.y));
        out_words[i] = *reinterpret_cast<const uint32_t *>(&activated);
      }
      result = make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    } else {
      const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
      uint32_t out_words[4];
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const __half2 pair = *reinterpret_cast<const __half2 *>(&words[i]);
        const float2 floats = __half22float2(pair);
        const __half2 activated = __floats2half2_rn(SquaredRelu(floats.x), SquaredRelu(floats.y));
        out_words[i] = *reinterpret_cast<const uint32_t *>(&activated);
      }
      result = make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    }
    output_vec[vec_index] = result;
  }

  const uint64_t tail_base = vec_count * kElementsPerVec;
  for (uint64_t index = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < element_count; index += stride) {
    output[index] = FromFloat<T>(SquaredRelu(ToFloat(input[index])));
  }
}

} // namespace relu2_kernel
} // namespace kernels
} // namespace omni_runtime

#pragma once
#include <cstdint>
#include <type_traits>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace gated_add_kernel {

template <typename T>
__global__ void GatedAddImpl(const T *const __restrict__ lhs, const T *const __restrict__ rhs,
                             const T *const __restrict__ gate, const uint64_t element_count,
                             const int32_t hidden_size, T *const __restrict__ output) {
  uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (; index < element_count; index += stride) {
    const int32_t dimension = static_cast<int32_t>(index % hidden_size);
    output[index] =
        FromFloat<T>(ToFloat(lhs[index]) + ToFloat(rhs[index]) * ToFloat(gate[dimension]));
  }
}

// 128-bit vectorized row-aligned GatedAdd: each thread block handles one row with zero modulo ops.
template <typename T>
__global__ void GatedAddRowVecImpl(const T *const __restrict__ lhs, const T *const __restrict__ rhs,
                                   const T *const __restrict__ gate, const int32_t rows,
                                   const int32_t hidden_size, T *const __restrict__ output) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  constexpr int32_t kElementsPerVec = static_cast<int32_t>(16U / sizeof(T));
  const int32_t vec_cols = hidden_size / kElementsPerVec;
  const int64_t row_vec_offset = static_cast<int64_t>(row) * vec_cols;
  const uint4 *const __restrict__ lhs_vec = reinterpret_cast<const uint4 *>(lhs) + row_vec_offset;
  const uint4 *const __restrict__ rhs_vec = reinterpret_cast<const uint4 *>(rhs) + row_vec_offset;
  const uint4 *const __restrict__ gate_vec = reinterpret_cast<const uint4 *>(gate);
  uint4 *const __restrict__ out_vec = reinterpret_cast<uint4 *>(output) + row_vec_offset;

  for (int32_t col = static_cast<int32_t>(threadIdx.x); col < vec_cols;
       col += static_cast<int32_t>(blockDim.x)) {
    const uint4 l_p = lhs_vec[col];
    const uint4 r_p = rhs_vec[col];
    const uint4 g_p = gate_vec[col];
    uint4 res;
    if constexpr (std::is_same_v<T, float>) {
      res.x = __float_as_uint(fmaf(__uint_as_float(r_p.x), __uint_as_float(g_p.x), __uint_as_float(l_p.x)));
      res.y = __float_as_uint(fmaf(__uint_as_float(r_p.y), __uint_as_float(g_p.y), __uint_as_float(l_p.y)));
      res.z = __float_as_uint(fmaf(__uint_as_float(r_p.z), __uint_as_float(g_p.z), __uint_as_float(l_p.z)));
      res.w = __float_as_uint(fmaf(__uint_as_float(r_p.w), __uint_as_float(g_p.w), __uint_as_float(l_p.w)));
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const uint32_t lw[4] = {l_p.x, l_p.y, l_p.z, l_p.w};
      const uint32_t rw[4] = {r_p.x, r_p.y, r_p.z, r_p.w};
      const uint32_t gw[4] = {g_p.x, g_p.y, g_p.z, g_p.w};
      uint32_t ow[4];
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 lf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&lw[i]));
        const float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&rw[i]));
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gw[i]));
        const __nv_bfloat162 packed =
            __floats2bfloat162_rn(fmaf(rf.x, gf.x, lf.x), fmaf(rf.y, gf.y, lf.y));
        ow[i] = *reinterpret_cast<const uint32_t *>(&packed);
      }
      res = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    } else {
      const uint32_t lw[4] = {l_p.x, l_p.y, l_p.z, l_p.w};
      const uint32_t rw[4] = {r_p.x, r_p.y, r_p.z, r_p.w};
      const uint32_t gw[4] = {g_p.x, g_p.y, g_p.z, g_p.w};
      uint32_t ow[4];
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 lf = __half22float2(*reinterpret_cast<const __half2 *>(&lw[i]));
        const float2 rf = __half22float2(*reinterpret_cast<const __half2 *>(&rw[i]));
        const float2 gf = __half22float2(*reinterpret_cast<const __half2 *>(&gw[i]));
        const __half2 packed = __floats2half2_rn(fmaf(rf.x, gf.x, lf.x), fmaf(rf.y, gf.y, lf.y));
        ow[i] = *reinterpret_cast<const uint32_t *>(&packed);
      }
      res = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    out_vec[col] = res;
  }
}

} // namespace gated_add_kernel
} // namespace kernels
} // namespace omni_runtime

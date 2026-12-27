#pragma once

#include <cfloat>
#include <cstdint>
#include <type_traits>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace batched_prefix_attention_kernel {

// Writes [batch_count, kv_size] newly rotated K/V into per-candidate suffix KV caches at slot
// *suffix_step (layout: [batch_count, max_suffix_tokens, kv_size]).
template <typename T>
__global__ void StoreSuffixKvImpl(const T *const __restrict__ key,
                                  const T *const __restrict__ value, const int32_t batch_count,
                                  const int32_t kv_size, const int32_t max_suffix_tokens,
                                  const int32_t *const suffix_step,
                                  T *const __restrict__ suffix_key_cache,
                                  T *const __restrict__ suffix_value_cache) {
  const int32_t step = *suffix_step;
  if (step < 0 || step >= max_suffix_tokens) {
    return;
  }
  const int64_t total = static_cast<int64_t>(batch_count) * kv_size;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; index < total; index += stride) {
    const int32_t batch = static_cast<int32_t>(index / kv_size);
    const int32_t col = static_cast<int32_t>(index % kv_size);
    const int64_t dst =
        (static_cast<int64_t>(batch) * max_suffix_tokens + step) * kv_size + col;
    suffix_key_cache[dst] = key[index];
    suffix_value_cache[dst] = value[index];
  }
}

// 4-warp (128-thread) shared-prefix + per-candidate-suffix GQA decode attention.
// Reads dynamic *prefix_length_ptr and *suffix_step from device memory so one resident CUDA Graph
// serves all scenes of any prompt length without graph re-capture.
template <typename T>
__global__ __launch_bounds__(128) void BatchedPrefixAttentionImpl(
    const T *const __restrict__ query, const T *const __restrict__ prefix_key_cache,
    const T *const __restrict__ prefix_value_cache, const T *const __restrict__ suffix_key_cache,
    const T *const __restrict__ suffix_value_cache, const int32_t *const prefix_length_ptr,
    const int32_t *const suffix_step, const int32_t batch_count, const int32_t max_prefix_tokens,
    const int32_t max_suffix_tokens, const int32_t query_heads, const int32_t kv_heads,
    const int32_t head_dim, T *const __restrict__ output) {
  const int32_t batch = static_cast<int32_t>(blockIdx.x);
  const int32_t q_head = static_cast<int32_t>(blockIdx.y);
  if (batch >= batch_count || q_head >= query_heads) {
    return;
  }
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t kv_head = q_head / (query_heads / kv_heads);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int32_t prefix_len = min(max(*prefix_length_ptr, 0), max_prefix_tokens);
  const int32_t suffix_len = min(max(*suffix_step + 1, 0), max_suffix_tokens);
  const int32_t total_keys = prefix_len + suffix_len;

  const int64_t q_base = (static_cast<int64_t>(batch) * query_heads + q_head) * head_dim;
  float q_reg[4] = {};
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (head_dim == 128) {
      const uint2 packed = *reinterpret_cast<const uint2 *>(query + q_base + lane * 4);
      const __nv_bfloat162 *const pair = reinterpret_cast<const __nv_bfloat162 *>(&packed);
      const float2 f0 = __bfloat1622float2(pair[0]);
      const float2 f1 = __bfloat1622float2(pair[1]);
      q_reg[0] = f0.x;
      q_reg[1] = f0.y;
      q_reg[2] = f1.x;
      q_reg[3] = f1.y;
    } else {
#pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        const int32_t d = lane * 4 + p;
        q_reg[p] = d < head_dim ? ToFloat(query[q_base + d]) : 0.0F;
      }
    }
  } else {
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t d = lane * 4 + p;
      q_reg[p] = d < head_dim ? ToFloat(query[q_base + d]) : 0.0F;
    }
  }

  const int64_t kv_stride = static_cast<int64_t>(kv_heads) * head_dim;
  const int64_t head_offset = static_cast<int64_t>(kv_head) * head_dim + lane * 4;
  const T *const batch_suffix_k =
      suffix_key_cache + static_cast<int64_t>(batch) * max_suffix_tokens * kv_stride;
  const T *const batch_suffix_v =
      suffix_value_cache + static_cast<int64_t>(batch) * max_suffix_tokens * kv_stride;

  float m_val = -FLT_MAX;
  float l_val = 0.0F;
  float acc[4] = {};

  auto attend_slot = [&](const T *const k_ptr, const T *const v_ptr) {
    float kf[4] = {};
    float vf[4] = {};
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      if (head_dim == 128) {
        const uint2 ku = *reinterpret_cast<const uint2 *>(k_ptr);
        const uint2 vu = *reinterpret_cast<const uint2 *>(v_ptr);
        const __nv_bfloat162 *const k2 = reinterpret_cast<const __nv_bfloat162 *>(&ku);
        const __nv_bfloat162 *const v2 = reinterpret_cast<const __nv_bfloat162 *>(&vu);
        const float2 kf0 = __bfloat1622float2(k2[0]);
        const float2 kf1 = __bfloat1622float2(k2[1]);
        const float2 vf0 = __bfloat1622float2(v2[0]);
        const float2 vf1 = __bfloat1622float2(v2[1]);
        kf[0] = kf0.x;
        kf[1] = kf0.y;
        kf[2] = kf1.x;
        kf[3] = kf1.y;
        vf[0] = vf0.x;
        vf[1] = vf0.y;
        vf[2] = vf1.x;
        vf[3] = vf1.y;
      } else {
#pragma unroll
        for (int32_t p = 0; p < 4; ++p) {
          const int32_t d = lane * 4 + p;
          kf[p] = d < head_dim ? ToFloat(k_ptr[p]) : 0.0F;
          vf[p] = d < head_dim ? ToFloat(v_ptr[p]) : 0.0F;
        }
      }
    } else {
#pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        const int32_t d = lane * 4 + p;
        kf[p] = d < head_dim ? ToFloat(k_ptr[p]) : 0.0F;
        vf[p] = d < head_dim ? ToFloat(v_ptr[p]) : 0.0F;
      }
    }
    float dot = fmaf(q_reg[0], kf[0], 0.0F);
    dot = fmaf(q_reg[1], kf[1], dot);
    dot = fmaf(q_reg[2], kf[2], dot);
    dot = fmaf(q_reg[3], kf[3], dot);
    dot = __shfl_sync(0xFFFFFFFFU, WarpReduceSum(dot), 0) * scale;
    const float new_m = fmaxf(m_val, dot);
    const float exp_old = m_val == -FLT_MAX ? 0.0F : __expf(m_val - new_m);
    const float exp_cur = __expf(dot - new_m);
    l_val = fmaf(l_val, exp_old, exp_cur);
    acc[0] = fmaf(acc[0], exp_old, exp_cur * vf[0]);
    acc[1] = fmaf(acc[1], exp_old, exp_cur * vf[1]);
    acc[2] = fmaf(acc[2], exp_old, exp_cur * vf[2]);
    acc[3] = fmaf(acc[3], exp_old, exp_cur * vf[3]);
    m_val = new_m;
  };

  for (int32_t kpos = warp; kpos < total_keys; kpos += 4) {
    if (kpos < prefix_len) {
      const int64_t off = static_cast<int64_t>(kpos) * kv_stride + head_offset;
      attend_slot(prefix_key_cache + off, prefix_value_cache + off);
    } else {
      const int32_t s_idx = kpos - prefix_len;
      const int64_t off = static_cast<int64_t>(s_idx) * kv_stride + head_offset;
      attend_slot(batch_suffix_k + off, batch_suffix_v + off);
    }
  }

  __shared__ float smem_m[4];
  __shared__ float smem_l[4];
  __shared__ float smem_o[4][128];
  if (lane == 0) {
    smem_m[warp] = m_val;
    smem_l[warp] = l_val;
  }
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t d = lane * 4 + p;
    if (d < 128) {
      smem_o[warp][d] = acc[p];
    }
  }
  __syncthreads();

  if (warp == 0) {
    float global_m = -FLT_MAX;
#pragma unroll
    for (int32_t w = 0; w < 4; ++w) {
      global_m = fmaxf(global_m, smem_m[w]);
    }
    float global_l = 0.0F;
    float merged[4] = {};
#pragma unroll
    for (int32_t w = 0; w < 4; ++w) {
      if (smem_m[w] != -FLT_MAX) {
        const float factor = __expf(smem_m[w] - global_m);
        global_l += smem_l[w] * factor;
#pragma unroll
        for (int32_t p = 0; p < 4; ++p) {
          const int32_t d = lane * 4 + p;
          if (d < head_dim) {
            merged[p] = fmaf(smem_o[w][d], factor, merged[p]);
          }
        }
      }
    }
    const float inv_l = global_l > 0.0F ? (1.0F / global_l) : 0.0F;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t d = lane * 4 + p;
      if (d < head_dim) {
        output[q_base + d] = FromFloat<T>(merged[p] * inv_l);
      }
    }
  }
}

} // namespace batched_prefix_attention_kernel
} // namespace kernels
} // namespace omni_runtime

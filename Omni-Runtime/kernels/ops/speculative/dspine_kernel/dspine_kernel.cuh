#pragma once

#include <cfloat>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace dspine_kernel {

constexpr float kF32Tiny = 1.1754943508222875e-38F;
constexpr int32_t kTopK = 16;
constexpr int32_t kTopkChunkSize = 256;

template <typename T>
__global__ void TapCopyImpl(const T *const input, __nv_bfloat16 *const output,
                            const int32_t token_count, const int32_t hidden_size,
                            const int32_t tap_index, const int32_t tap_count) {
  const uint64_t total = static_cast<uint64_t>(token_count) * hidden_size;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const uint64_t token = idx / hidden_size;
  const uint64_t col = idx % hidden_size;
  const uint64_t dst =
      (token * static_cast<uint64_t>(tap_count) + static_cast<uint64_t>(tap_index)) * hidden_size +
      col;
  output[dst] = FromFloat<__nv_bfloat16>(ToFloat(input[idx]));
}

template <typename T>
__global__ void FillBlockIdsImpl(const int32_t *const anchor_token, int32_t *const output,
                                 const int32_t block_size, const int32_t mask_token_id) {
  const int32_t idx = static_cast<int32_t>(threadIdx.x);
  if (idx >= block_size) {
    return;
  }
  output[idx] = idx == 0 ? *anchor_token : mask_token_id;
}

__device__ __forceinline__ void NormAndRopeHead(const __nv_bfloat16 *const src,
                                                const float *const norm_weight,
                                                const int32_t head_dim, const int32_t position,
                                                const float epsilon, const float frequency_base,
                                                __nv_bfloat16 *const dst) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t half_dim = head_dim >> 1;
  float vals[4] = {};
  float sq_sum = 0.0F;
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t d = lane + p * 32;
    if (d < head_dim) {
      vals[p] = ToFloat(src[d]);
      sq_sum = fmaf(vals[p], vals[p], sq_sum);
    }
  }
  sq_sum = __shfl_sync(0xFFFFFFFFU, WarpReduceSum(sq_sum), 0);
  const float inv_rms = rsqrtf(sq_sum / static_cast<float>(head_dim) + epsilon);
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t d = lane + p * 32;
    if (d < head_dim) {
      vals[p] = vals[p] * inv_rms * norm_weight[d];
    }
  }
#pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t d = lane + p * 32;
    if (d < half_dim) {
      const float freq =
          1.0F / powf(frequency_base, static_cast<float>(2 * d) / static_cast<float>(head_dim));
      const float angle = static_cast<float>(position) * freq;
      float s = 0.0F;
      float c = 0.0F;
      __sincosf(angle, &s, &c);
      const float x0 = vals[p];
      const float x1 = vals[p + 2];
      dst[d] = FromFloat<__nv_bfloat16>(x0 * c - x1 * s);
      dst[d + half_dim] = FromFloat<__nv_bfloat16>(x1 * c + x0 * s);
    }
  }
}

template <typename T>
__global__ void ContextRopeCacheImpl(const __nv_bfloat16 *const key,
                                     const __nv_bfloat16 *const value,
                                     const float *const key_weight,
                                     const int32_t *const ring_position,
                                     __nv_bfloat16 *const key_cache,
                                     __nv_bfloat16 *const value_cache, const int32_t token_count,
                                     const int32_t kv_heads, const int32_t head_dim,
                                     const int32_t sliding_window, const float epsilon,
                                     const float frequency_base) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  if (token >= token_count || head >= kv_heads) {
    return;
  }
  const int32_t pos = *ring_position + token;
  const int32_t slot = pos % sliding_window;
  const uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * head_dim;
  const uint64_t src_off = static_cast<uint64_t>(token) * kv_stride +
                           static_cast<uint64_t>(head) * head_dim;
  const uint64_t dst_off = static_cast<uint64_t>(slot) * kv_stride +
                           static_cast<uint64_t>(head) * head_dim;
  NormAndRopeHead(key + src_off, key_weight, head_dim, pos, epsilon, frequency_base,
                  key_cache + dst_off);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t d = lane + p * 32;
    if (d < head_dim) {
      value_cache[dst_off + d] = value[src_off + d];
    }
  }
}

template <typename T>
__global__ void DraftQkNormRopeImpl(__nv_bfloat16 *const query, __nv_bfloat16 *const key,
                                    const float *const query_weight, const float *const key_weight,
                                    const int32_t *const ring_position, const int32_t block_size,
                                    const int32_t query_heads, const int32_t kv_heads,
                                    const int32_t head_dim, const float epsilon,
                                    const float frequency_base) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  if (token >= block_size) {
    return;
  }
  const int32_t pos = *ring_position + token;
  if (head < query_heads) {
    const uint64_t off = (static_cast<uint64_t>(token) * query_heads + head) * head_dim;
    NormAndRopeHead(query + off, query_weight, head_dim, pos, epsilon, frequency_base, query + off);
  } else {
    const int32_t kv_head = head - query_heads;
    if (kv_head < kv_heads) {
      const uint64_t off = (static_cast<uint64_t>(token) * kv_heads + kv_head) * head_dim;
      NormAndRopeHead(key + off, key_weight, head_dim, pos, epsilon, frequency_base, key + off);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void DraftSlidingAttentionImpl(
    const __nv_bfloat16 *const query, const __nv_bfloat16 *const prop_key,
    const __nv_bfloat16 *const prop_value, const __nv_bfloat16 *const key_cache,
    const __nv_bfloat16 *const value_cache, const int32_t *const ring_position,
    const int32_t block_size, const int32_t query_heads, const int32_t kv_heads,
    const int32_t head_dim, const int32_t sliding_window, __nv_bfloat16 *const output) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t q_head = static_cast<int32_t>(blockIdx.y);
  if (token >= block_size || q_head >= query_heads) {
    return;
  }
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t kv_head = q_head / (query_heads / kv_heads);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const uint64_t q_off = (static_cast<uint64_t>(token) * query_heads + q_head) * head_dim;
  float q[4] = {};
  if (lane * 4 + 3 < head_dim) {
    const uint2 q_u2 = *reinterpret_cast<const uint2 *>(query + q_off + lane * 4);
    const __nv_bfloat162 *const q2 = reinterpret_cast<const __nv_bfloat162 *>(&q_u2);
    const float2 qf0 = __bfloat1622float2(q2[0]);
    const float2 qf1 = __bfloat1622float2(q2[1]);
    q[0] = qf0.x;
    q[1] = qf0.y;
    q[2] = qf1.x;
    q[3] = qf1.y;
  }
  const int32_t total_ctx = *ring_position;
  const int32_t qpos = total_ctx + token;
  const int32_t ctx_start = max(0, qpos - sliding_window + 1);
  const uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * head_dim;
  const uint64_t head_off = static_cast<uint64_t>(kv_head) * head_dim + lane * 4;
  float m_val = -FLT_MAX;
  float l_val = 0.0F;
  float acc[4] = {};

  auto attend_kv = [&](const __nv_bfloat16 *const k_ptr, const __nv_bfloat16 *const v_ptr) {
    const uint2 k_u2 = *reinterpret_cast<const uint2 *>(k_ptr);
    const uint2 v_u2 = *reinterpret_cast<const uint2 *>(v_ptr);
    const __nv_bfloat162 *const k2 = reinterpret_cast<const __nv_bfloat162 *>(&k_u2);
    const __nv_bfloat162 *const v2 = reinterpret_cast<const __nv_bfloat162 *>(&v_u2);
    const float2 kf0 = __bfloat1622float2(k2[0]);
    const float2 kf1 = __bfloat1622float2(k2[1]);
    const float2 vf0 = __bfloat1622float2(v2[0]);
    const float2 vf1 = __bfloat1622float2(v2[1]);
    float dot = fmaf(q[0], kf0.x, 0.0F);
    dot = fmaf(q[1], kf0.y, dot);
    dot = fmaf(q[2], kf1.x, dot);
    dot = fmaf(q[3], kf1.y, dot);
    dot = __shfl_sync(0xFFFFFFFFU, WarpReduceSum(dot), 0) * scale;
    const float new_m = fmaxf(m_val, dot);
    const float exp_old = m_val == -FLT_MAX ? 0.0F : __expf(m_val - new_m);
    const float exp_cur = __expf(dot - new_m);
    l_val = fmaf(l_val, exp_old, exp_cur);
    acc[0] = fmaf(acc[0], exp_old, exp_cur * vf0.x);
    acc[1] = fmaf(acc[1], exp_old, exp_cur * vf0.y);
    acc[2] = fmaf(acc[2], exp_old, exp_cur * vf1.x);
    acc[3] = fmaf(acc[3], exp_old, exp_cur * vf1.y);
    m_val = new_m;
  };

  for (int32_t kpos = ctx_start + warp; kpos < total_ctx; kpos += 4) {
    const int32_t slot = kpos % sliding_window;
    const uint64_t off = static_cast<uint64_t>(slot) * kv_stride + head_off;
    attend_kv(key_cache + off, value_cache + off);
  }
  if (warp == 0) {
    for (int32_t j = 0; j <= token; ++j) {
      const uint64_t off = static_cast<uint64_t>(j) * kv_stride + head_off;
      attend_kv(prop_key + off, prop_value + off);
    }
  }

  __shared__ float sm_m[4];
  __shared__ float sm_l[4];
  __shared__ float sm_acc[4][128];
  if (lane == 0) {
    sm_m[warp] = m_val;
    sm_l[warp] = l_val;
  }
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    sm_acc[warp][lane * 4 + p] = acc[p];
  }
  __syncthreads();
  if (warp == 0) {
    float g_m = -FLT_MAX;
#pragma unroll
    for (int32_t w = 0; w < 4; ++w) {
      g_m = fmaxf(g_m, sm_m[w]);
    }
    float g_l = 0.0F;
    float g_acc[4] = {};
#pragma unroll
    for (int32_t w = 0; w < 4; ++w) {
      if (sm_l[w] > 0.0F) {
        const float factor = __expf(sm_m[w] - g_m);
        g_l = fmaf(sm_l[w], factor, g_l);
#pragma unroll
        for (int32_t p = 0; p < 4; ++p) {
          g_acc[p] = fmaf(sm_acc[w][lane * 4 + p], factor, g_acc[p]);
        }
      }
    }
    const float inv_l = g_l > 0.0F ? (1.0F / g_l) : 0.0F;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t d = lane * 4 + p;
      if (d < head_dim) {
        output[q_off + d] = FromFloat<__nv_bfloat16>(g_acc[p] * inv_l);
      }
    }
  }
}

template <typename T>
__global__ void BridgeNormImpl(const __nv_bfloat16 *const input, __nv_bfloat16 *const output,
                               float *const rms_output, const int32_t rows, const int32_t width,
                               const float epsilon, const bool is_code_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const __nv_bfloat16 *const src = input + static_cast<uint64_t>(row) * width;
  __nv_bfloat16 *const dst = output + static_cast<uint64_t>(row) * width;
  float sum = 0.0F;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < width;
       d += static_cast<int32_t>(blockDim.x)) {
    const float v = ToFloat(src[d]);
    sum = fmaf(v, v, sum);
  }
  __shared__ float warp_scratch[8];
  const float total_sq = BlockReduceSum(sum, warp_scratch);
  float scale = 0.0F;
  if (is_code_scale) {
    scale = sqrtf(static_cast<float>(width)) / (sqrtf(total_sq) + epsilon);
  } else {
    const float rms = sqrtf(fmaxf(total_sq / static_cast<float>(width), kF32Tiny));
    if (threadIdx.x == 0 && rms_output != nullptr) {
      rms_output[row] = rms;
    }
    scale = 1.0F / (rms + epsilon);
  }
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < width;
       d += static_cast<int32_t>(blockDim.x)) {
    dst[d] = FromFloat<__nv_bfloat16>(ToFloat(src[d]) * scale);
  }
}

template <typename T>
__global__ void BridgeGateImpl(const __nv_bfloat16 *const packed, const __nv_bfloat16 *const tsv,
                               const int32_t *const anchor_token, const float *const gate_bias,
                               __nv_bfloat16 *const output, const int32_t block_size,
                               const int32_t rank) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t r = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (row >= block_size || r >= rank) {
    return;
  }
  if (row == 0) {
    output[r] = FromFloat<__nv_bfloat16>(0.0F);
    return;
  }
  const float q = ToFloat(packed[static_cast<uint64_t>(row) * (3 * rank) + r]);
  float s = 0.0F;
  float v = 0.0F;
  if (row == 1) {
    const uint64_t anchor = static_cast<uint64_t>(*anchor_token);
    const uint64_t base = anchor * static_cast<uint64_t>(2 * rank);
    s = ToFloat(tsv[base + r]);
    v = ToFloat(tsv[base + rank + r]);
  } else {
    const uint64_t prev_base = static_cast<uint64_t>(row - 1) * (3 * rank);
    s = ToFloat(packed[prev_base + rank + r]);
    v = ToFloat(packed[prev_base + 2 * rank + r]);
  }
  const float gate = 1.0F / (1.0F + expf(-(q + s + gate_bias[r])));
  output[static_cast<uint64_t>(row) * rank + r] = FromFloat<__nv_bfloat16>(gate * v);
}

template <typename T>
__global__ void BridgeResidualNormImpl(const __nv_bfloat16 *const raw, const float *const rms,
                                       const __nv_bfloat16 *const delta,
                                       const float *const norm_weight, __nv_bfloat16 *const output,
                                       __nv_bfloat16 *const residual_output,
                                       float *const denom_output, const int32_t block_size,
                                       const int32_t hidden_size, const float epsilon) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= block_size) {
    return;
  }
  const uint64_t base = static_cast<uint64_t>(row) * hidden_size;
  const float row_rms = row > 0 ? rms[row] : 0.0F;
  float sq_sum = 0.0F;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size;
       d += static_cast<int32_t>(blockDim.x)) {
    const float raw_val = ToFloat(raw[base + d]);
    const float out_val =
        row > 0 ? ToFloat(FromFloat<__nv_bfloat16>(fmaf(row_rms, ToFloat(delta[base + d]), raw_val)))
                : raw_val;
    if (residual_output != nullptr) {
      residual_output[base + d] = FromFloat<__nv_bfloat16>(out_val);
    }
    sq_sum = fmaf(out_val, out_val, sq_sum);
  }
  __shared__ float warp_scratch[8];
  const float total_sq = BlockReduceSum(sq_sum, warp_scratch);
  const float denom = sqrtf(total_sq / static_cast<float>(hidden_size) + epsilon);
  const float inv_denom = 1.0F / denom;
  if (threadIdx.x == 0 && denom_output != nullptr) {
    denom_output[row] = denom;
  }
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size;
       d += static_cast<int32_t>(blockDim.x)) {
    const float out_val =
        residual_output != nullptr
            ? ToFloat(residual_output[base + d])
            : (row > 0 ? ToFloat(FromFloat<__nv_bfloat16>(
                             fmaf(row_rms, ToFloat(delta[base + d]), ToFloat(raw[base + d]))))
                       : ToFloat(raw[base + d]));
    const float unit = ToFloat(FromFloat<__nv_bfloat16>(out_val * inv_denom));
    output[base + d] = FromFloat<__nv_bfloat16>(unit * norm_weight[d]);
  }
}

template <typename T>
__global__ void TopkChunkMaxImpl(const T *const logits, float *const chunk_max,
                                 const int32_t rows, const int32_t vocab_size,
                                 const int32_t num_chunks) {
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (row >= rows || chunk >= num_chunks) {
    return;
  }
  const int32_t idx = chunk * kTopkChunkSize + static_cast<int32_t>(threadIdx.x);
  const float val = idx < vocab_size
                        ? ToFloat(logits[static_cast<uint64_t>(row) * vocab_size + idx])
                        : -FLT_MAX;
  __shared__ float warp_scratch[8];
  const float best = BlockReduceMax(val, warp_scratch);
  if (threadIdx.x == 0) {
    chunk_max[static_cast<uint64_t>(row) * num_chunks + chunk] = best;
  }
}

template <typename T>
__global__ void Top16SelectImpl(const T *const logits, const float *const chunk_max,
                                int32_t *const cand_ids, float *const cand_vals,
                                const int32_t rows, const int32_t vocab_size,
                                const int32_t num_chunks) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ int32_t top_chunks[kTopK];
  __shared__ float sm_val[8];
  __shared__ int32_t sm_idx[8];

  auto block_argmax = [&](float local_val, int32_t local_idx, float *const out_val,
                          int32_t *const out_idx) {
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFU, local_val, offset);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFU, local_idx, offset);
      if (ov > local_val || (ov == local_val && oi < local_idx)) {
        local_val = ov;
        local_idx = oi;
      }
    }
    if (lane == 0) {
      sm_val[warp] = local_val;
      sm_idx[warp] = local_idx;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = -FLT_MAX;
      int32_t bi = 0;
      for (int32_t w = 0; w < 8; ++w) {
        if (sm_val[w] > bv || (sm_val[w] == bv && sm_idx[w] < bi)) {
          bv = sm_val[w];
          bi = sm_idx[w];
        }
      }
      sm_val[0] = bv;
      sm_idx[0] = bi;
    }
    __syncthreads();
    *out_val = sm_val[0];
    *out_idx = sm_idx[0];
    __syncthreads();
  };

  // Stage 1: Pick the top-16 chunks out of num_chunks.
  for (int32_t k = 0; k < kTopK; ++k) {
    float best_v = -FLT_MAX;
    int32_t best_c = num_chunks;
    for (int32_t c = tid; c < num_chunks; c += 256) {
      bool is_taken = false;
      for (int32_t p = 0; p < k; ++p) {
        if (top_chunks[p] == c) {
          is_taken = true;
          break;
        }
      }
      if (!is_taken) {
        const float v = chunk_max[static_cast<uint64_t>(row) * num_chunks + c];
        if (v > best_v || (v == best_v && c < best_c)) {
          best_v = v;
          best_c = c;
        }
      }
    }
    float chosen_v = -FLT_MAX;
    int32_t chosen_c = 0;
    block_argmax(best_v, best_c, &chosen_v, &chosen_c);
    if (tid == 0) {
      top_chunks[k] = chosen_c;
    }
    __syncthreads();
  }

  // Stage 2: Pick exact top-16 tokens across the 16 selected chunks (4096 elements).
  __shared__ int32_t chosen_ids[kTopK];
  const T *const row_logits = logits + static_cast<uint64_t>(row) * vocab_size;
  for (int32_t k = 0; k < kTopK; ++k) {
    float best_v = -FLT_MAX;
    int32_t best_id = vocab_size;
    for (int32_t s = 0; s < kTopK; ++s) {
      const int32_t id = top_chunks[s] * kTopkChunkSize + tid;
      if (id < vocab_size) {
        bool is_taken = false;
        for (int32_t p = 0; p < k; ++p) {
          if (chosen_ids[p] == id) {
            is_taken = true;
            break;
          }
        }
        if (!is_taken) {
          const float v = ToFloat(row_logits[id]);
          if (v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
          }
        }
      }
    }
    float out_v = -FLT_MAX;
    int32_t out_id = 0;
    block_argmax(best_v, best_id, &out_v, &out_id);
    if (tid == 0) {
      chosen_ids[k] = out_id;
      cand_ids[row * kTopK + k] = out_id;
      cand_vals[row * kTopK + k] = out_v;
    }
    __syncthreads();
  }
}

template <typename T>
__global__ __launch_bounds__(512) void SerialRefineImpl(
    const int32_t *const anchor_token, const float *const rms, const float *const denom,
    const __nv_bfloat16 *const packed, const __nv_bfloat16 *const last_msg,
    const __nv_bfloat16 *const tsv, const __nv_bfloat16 *const tg, const float *const gate_bias,
    const int32_t *const cand_ids, const float *const cand_vals, const int32_t block_size,
    const int32_t rank, int32_t *const output) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  __shared__ float scores[kTopK];
  __shared__ int32_t prev_token;
  if (threadIdx.x == 0) {
    prev_token = *anchor_token;
  }
  __syncthreads();
  const int32_t draft_count = block_size - 1;
  for (int32_t step = 0; step < draft_count; ++step) {
    const int32_t col = step + 1;
    const int32_t cid = cand_ids[step * kTopK + warp];
    const uint64_t prev_base = static_cast<uint64_t>(prev_token) * static_cast<uint64_t>(2 * rank);
    const uint64_t q_base = static_cast<uint64_t>(col) * static_cast<uint64_t>(3 * rank);
    const uint64_t msg_base = static_cast<uint64_t>(col) * static_cast<uint64_t>(rank);
    const uint64_t tg_base = static_cast<uint64_t>(cid) * static_cast<uint64_t>(rank);
    float dot = 0.0F;
    for (int32_t r = lane; r < rank; r += 32) {
      const float q = ToFloat(packed[q_base + r]);
      const float s = ToFloat(tsv[prev_base + r]);
      const float v = ToFloat(tsv[prev_base + rank + r]);
      const float m_exact = (1.0F / (1.0F + expf(-(q + s + gate_bias[r])))) * v;
      const float m_approx = ToFloat(last_msg[msg_base + r]);
      dot = fmaf(m_exact - m_approx, ToFloat(tg[tg_base + r]), dot);
    }
    dot = WarpReduceSum(dot);
    if (lane == 0) {
      scores[warp] = fmaf(rms[col], dot, denom[col] * cand_vals[step * kTopK + warp]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int32_t best = 0;
      float best_score = scores[0];
      for (int32_t c = 1; c < kTopK; ++c) {
        if (scores[c] > best_score ||
            (scores[c] == best_score && cand_ids[step * kTopK + c] < cand_ids[step * kTopK + best])) {
          best_score = scores[c];
          best = c;
        }
      }
      const int32_t chosen = cand_ids[step * kTopK + best];
      output[step] = chosen;
      prev_token = chosen;
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void BuildTgImpl(const uint8_t *const head_weight, const float *const norm_weight,
                            const __nv_bfloat16 *const write_weight, __nv_bfloat16 *const output,
                            const int32_t vocab_size, const int32_t hidden_size, const int32_t rank,
                            const int32_t head_weight_type, const bool is_soa_head) {
  constexpr int32_t kRankTile = 16;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t r_base = static_cast<int32_t>(blockIdx.y) * kRankTile;
  if (v >= vocab_size || r_base >= rank) {
    return;
  }
  float sums[kRankTile] = {};
  if (head_weight_type == 30) {
    const __nv_bfloat16 *const row =
        reinterpret_cast<const __nv_bfloat16 *>(head_weight) + static_cast<uint64_t>(v) * hidden_size;
    for (int32_t h = lane; h < hidden_size; h += 32) {
      const float hw = ToFloat(FromFloat<__nv_bfloat16>(ToFloat(row[h]) * norm_weight[h]));
      const __nv_bfloat16 *const w_ptr = write_weight + static_cast<uint64_t>(h) * rank + r_base;
#pragma unroll
      for (int32_t k = 0; k < kRankTile; ++k) {
        if (r_base + k < rank) {
          sums[k] = fmaf(hw, ToFloat(w_ptr[k]), sums[k]);
        }
      }
    }
  } else if (head_weight_type == 8) {
    const int32_t blocks = hidden_size / 32;
    const uint8_t *const row = head_weight + static_cast<uint64_t>(v) * (blocks * 34U);
    if (is_soa_head) {
      const int8_t *const qs = reinterpret_cast<const int8_t *>(row);
      const __half *const sc = reinterpret_cast<const __half *>(row + hidden_size);
      for (int32_t h = lane; h < hidden_size; h += 32) {
        const float val = static_cast<float>(qs[h]) * __half2float(sc[h >> 5]);
        const float hw = ToFloat(FromFloat<__nv_bfloat16>(val * norm_weight[h]));
        const __nv_bfloat16 *const w_ptr = write_weight + static_cast<uint64_t>(h) * rank + r_base;
#pragma unroll
        for (int32_t k = 0; k < kRankTile; ++k) {
          if (r_base + k < rank) {
            sums[k] = fmaf(hw, ToFloat(w_ptr[k]), sums[k]);
          }
        }
      }
    } else {
      for (int32_t h = lane; h < hidden_size; h += 32) {
        const uint8_t *const blk = row + static_cast<uint64_t>(h >> 5) * 34U;
        const float sc = __half2float(*reinterpret_cast<const __half *>(blk));
        const float val = static_cast<float>(reinterpret_cast<const int8_t *>(blk + 2)[h & 31]) * sc;
        const float hw = ToFloat(FromFloat<__nv_bfloat16>(val * norm_weight[h]));
        const __nv_bfloat16 *const w_ptr = write_weight + static_cast<uint64_t>(h) * rank + r_base;
#pragma unroll
        for (int32_t k = 0; k < kRankTile; ++k) {
          if (r_base + k < rank) {
            sums[k] = fmaf(hw, ToFloat(w_ptr[k]), sums[k]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int32_t k = 0; k < kRankTile; ++k) {
    const float total = WarpReduceSum(sums[k]);
    if (lane == 0 && r_base + k < rank) {
      output[static_cast<uint64_t>(v) * rank + r_base + k] = FromFloat<__nv_bfloat16>(total);
    }
  }
}

} // namespace dspine_kernel
} // namespace kernels
} // namespace omni_runtime

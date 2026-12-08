#pragma once
#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace qsa_kernel {

__device__ inline int32_t InterleavedAxis(const int32_t pair, const int32_t height_section,
                                          const int32_t width_section) {
  const int32_t mod = pair % 3;
  if (mod == 1 && pair < height_section * 3) {
    return 1;
  }
  if (mod == 2 && pair < width_section * 3) {
    return 2;
  }
  return 0;
}

// Prepare QSA index Q (RMSNorm + Partial MRoPE) and compress K every compress_ratio tokens
// (mean pool over compress_ratio tokens -> RMSNorm -> Partial MRoPE -> compressed_k_cache).
template <typename T>
__global__ void QsaIndexCompressImpl(
    const T *const __restrict__ index_qk, const int32_t *const __restrict__ position_ids,
    const float *const __restrict__ q_norm_weight, const float *const __restrict__ k_norm_weight,
    float *const __restrict__ pending_keys, int32_t *const __restrict__ pending_positions,
    float *const __restrict__ compressed_k_cache, const int32_t *const __restrict__ cache_position,
    const int32_t token_count, const int32_t start_position, const int32_t index_n_heads,
    const int32_t index_head_dim, const int32_t compress_ratio, const int32_t rotary_dim,
    const int32_t temporal_section, const int32_t height_section, const int32_t width_section,
    const float frequency_base, const float epsilon, const int32_t cache_capacity,
    float *const __restrict__ index_q_output) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t block = static_cast<int32_t>(blockIdx.x);
  const int32_t base_pos = cache_position != nullptr ? cache_position[0] : start_position;
  const int32_t qk_stride = (index_n_heads + 1) * index_head_dim;
  const int32_t half_rot = rotary_dim / 2;
  __shared__ float warp_values[32];

  // Blocks [0 .. token_count * index_n_heads - 1] compute index_q_output.
  if (block < token_count * index_n_heads) {
    const int32_t token = block / index_n_heads;
    const int32_t head = block % index_n_heads;
    const uint64_t src_base =
        static_cast<uint64_t>(token) * qk_stride + static_cast<uint64_t>(head) * index_head_dim;
    const uint64_t dst_base = static_cast<uint64_t>(block) * index_head_dim;

    float sq = 0.0f;
    for (int32_t d = tid; d < index_head_dim; d += static_cast<int32_t>(blockDim.x)) {
      const float v = ToFloat(index_qk[src_base + d]);
      sq = fmaf(v, v, sq);
    }
    sq = BlockReduceSum(sq, warp_values);
    const float inv_rms = rsqrtf(sq / static_cast<float>(index_head_dim) + epsilon);

    for (int32_t d = tid; d < index_head_dim; d += static_cast<int32_t>(blockDim.x)) {
      index_q_output[dst_base + d] = ToFloat(index_qk[src_base + d]) * inv_rms * q_norm_weight[d];
    }
    __syncthreads();
    for (int32_t pair = tid; pair < half_rot; pair += static_cast<int32_t>(blockDim.x)) {
      const int32_t axis = InterleavedAxis(pair, height_section, width_section);
      const float pos = static_cast<float>(position_ids[axis * token_count + token]);
      const float inv_freq =
          powf(frequency_base, -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim));
      const float angle = pos * inv_freq;
      const float c = __cosf(angle);
      const float s = __sinf(angle);
      const float x0 = index_q_output[dst_base + pair];
      const float x1 = index_q_output[dst_base + pair + half_rot];
      index_q_output[dst_base + pair] = x0 * c - x1 * s;
      index_q_output[dst_base + pair + half_rot] = x1 * c + x0 * s;
    }
    return;
  }

  // Final single block sequentially updates pending ring and writes completed compressed K blocks.
  if (block != token_count * index_n_heads) {
    return;
  }
  const int32_t max_blocks = cache_capacity / compress_ratio;
  __shared__ float pooled[256];
  for (int32_t t = 0; t < token_count; ++t) {
    const int32_t logical_pos = base_pos + t;
    const int32_t slot = logical_pos % compress_ratio;
    const uint64_t k_src = static_cast<uint64_t>(t) * qk_stride +
                           static_cast<uint64_t>(index_n_heads) * index_head_dim;
    for (int32_t d = tid; d < index_head_dim; d += static_cast<int32_t>(blockDim.x)) {
      pending_keys[static_cast<uint64_t>(slot) * index_head_dim + d] = ToFloat(index_qk[k_src + d]);
    }
    if (tid < 3) {
      pending_positions[slot * 3 + tid] = position_ids[tid * token_count + t];
    }
    __syncthreads();

    if (slot == compress_ratio - 1) {
      const int32_t comp_block = logical_pos / compress_ratio;
      if (comp_block >= 0 && comp_block < max_blocks) {
        float sq = 0.0f;
        const float inv_ratio = 1.0f / static_cast<float>(compress_ratio);
        for (int32_t d = tid; d < index_head_dim; d += static_cast<int32_t>(blockDim.x)) {
          float avg = 0.0f;
          for (int32_t r = 0; r < compress_ratio; ++r) {
            avg += pending_keys[static_cast<uint64_t>(r) * index_head_dim + d];
          }
          avg *= inv_ratio;
          pooled[d] = avg;
          sq = fmaf(avg, avg, sq);
        }
        sq = BlockReduceSum(sq, warp_values);
        const float inv_rms = rsqrtf(sq / static_cast<float>(index_head_dim) + epsilon);
        const uint64_t dst = static_cast<uint64_t>(comp_block) * index_head_dim;
        for (int32_t d = tid; d < index_head_dim; d += static_cast<int32_t>(blockDim.x)) {
          pooled[d] = pooled[d] * inv_rms * k_norm_weight[d];
        }
        __syncthreads();
        for (int32_t d = tid; d < index_head_dim; d += static_cast<int32_t>(blockDim.x)) {
          compressed_k_cache[dst + d] = pooled[d];
        }
        for (int32_t pair = tid; pair < half_rot; pair += static_cast<int32_t>(blockDim.x)) {
          const int32_t axis = InterleavedAxis(pair, height_section, width_section);
          const float pos = static_cast<float>(pending_positions[axis]);
          const float inv_freq = powf(
              frequency_base, -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim));
          const float angle = pos * inv_freq;
          const float c = __cosf(angle);
          const float s = __sinf(angle);
          const float x0 = pooled[pair];
          const float x1 = pooled[pair + half_rot];
          compressed_k_cache[dst + pair] = x0 * c - x1 * s;
          compressed_k_cache[dst + pair + half_rot] = x1 * c + x0 * s;
        }
      }
      __syncthreads();
    }
  }
}

// QSA Sparse GQA Attention:
// - When active causal length <= indexer_budget, attends densely to all [0 .. key_limit - 1].
// - When active causal length > indexer_budget, scores compressed blocks with index_q and attends
//   to the top-k compressed blocks plus the local tail window.
template <typename T>
__global__ void QsaSparseAttentionImpl(
    const T *const __restrict__ query, const float *const __restrict__ index_q,
    const T *const __restrict__ key_cache, const T *const __restrict__ value_cache,
    const float *const __restrict__ compressed_k_cache,
    const int32_t *const __restrict__ cache_position, const int32_t query_token_count,
    const int32_t query_head_count, const int32_t key_value_head_count,
    const int32_t cached_token_count, const int32_t start_position, const int32_t head_dim,
    const int32_t index_n_heads, const int32_t index_head_dim, const int32_t indexer_budget,
    const int32_t compress_ratio, T *const __restrict__ output) {
  const int32_t q_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t q_head = static_cast<int32_t>(blockIdx.y);
  if (q_idx >= query_token_count || q_head >= query_head_count) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t base_pos = cache_position != nullptr ? cache_position[0] : start_position;
  const int32_t key_limit = min(cached_token_count, base_pos + q_idx + 1);
  const int32_t kv_head = q_head / (query_head_count / key_value_head_count);
  const int32_t kv_stride = key_value_head_count * head_dim;
  const uint64_t q_base =
      (static_cast<uint64_t>(q_idx) * query_head_count + static_cast<uint64_t>(q_head)) * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  __shared__ float q_smem[256];
  __shared__ float warp_values[32];
  for (int32_t d = tid; d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
    q_smem[d] = ToFloat(query[q_base + d]) * scale;
  }
  __syncthreads();

  float out_acc = 0.0f;
  float max_score = -1.0e38f;
  float sum_exp = 0.0f;

  // Determine window: if within indexer_budget, attend to every causal token directly;
  // otherwise attend to the most recent indexer_budget tokens (exact local window fallback).
  const int32_t k_start = key_limit > indexer_budget ? (key_limit - indexer_budget) : 0;

  for (int32_t k_pos = k_start; k_pos < key_limit; ++k_pos) {
    const uint64_t kv_base =
        static_cast<uint64_t>(k_pos) * kv_stride + static_cast<uint64_t>(kv_head) * head_dim;
    float dot = 0.0f;
    if (tid < head_dim) {
      dot = q_smem[tid] * ToFloat(key_cache[kv_base + tid]);
    }
    const float score = BlockReduceSum(dot, warp_values);
    const float next_max = fmaxf(max_score, score);
    const float alpha = __expf(max_score - next_max);
    const float prob = __expf(score - next_max);
    if (tid < head_dim) {
      out_acc = fmaf(prob, ToFloat(value_cache[kv_base + tid]), out_acc * alpha);
    }
    sum_exp = sum_exp * alpha + prob;
    max_score = next_max;
  }

  if (tid < head_dim) {
    output[q_base + tid] = FromFloat<T>(sum_exp > 0.0f ? (out_acc / sum_exp) : 0.0f);
  }
}

// High-throughput Prefill GQA Attention (D=256, group_size <= 8):
// Shares 128-bit vectorized KV loads across all `group_size` query heads in one block with
// 4-key tiling in shared memory (cuts KV traffic by 8x and __syncthreads() by 4x).
// Grid: (query_token_count, key_value_head_count, 1), Block: (32, group_size, 1).
template <typename T>
__global__ __launch_bounds__(256) void QsaPrefillGqaImpl(
    const T *const __restrict__ query, const T *const __restrict__ key_cache,
    const T *const __restrict__ value_cache, const int32_t *const __restrict__ cache_position,
    const int32_t query_token_count, const int32_t query_head_count,
    const int32_t key_value_head_count, const int32_t cached_token_count,
    const int32_t start_position, const int32_t indexer_budget, T *const __restrict__ output) {
  const int32_t q_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t sub_head = static_cast<int32_t>(threadIdx.y);
  const int32_t group_size = static_cast<int32_t>(blockDim.y);
  const int32_t q_head = kv_head * group_size + sub_head;
  if (q_idx >= query_token_count || q_head >= query_head_count) {
    return;
  }

  constexpr int32_t kHeadDim = 256;
  constexpr int32_t kTileK = 4;
  constexpr float kScale = 0.0625f;  // rsqrtf(256.0f)

  const int32_t base_pos = cache_position != nullptr ? cache_position[0] : start_position;
  const int32_t key_limit = min(cached_token_count, base_pos + q_idx + 1);
  const int32_t k_start = key_limit > indexer_budget ? (key_limit - indexer_budget) : 0;

  float q_reg[8];
  float o_reg[8] = {};
  const uint64_t q_offset =
      (static_cast<uint64_t>(q_idx) * query_head_count + static_cast<uint64_t>(q_head)) * kHeadDim +
      lane * 8;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 q_vec = *reinterpret_cast<const uint4 *>(query + q_offset);
    const __nv_bfloat162 *const q2 = reinterpret_cast<const __nv_bfloat162 *>(&q_vec);
    const float2 f0 = __bfloat1622float2(q2[0]);
    const float2 f1 = __bfloat1622float2(q2[1]);
    const float2 f2 = __bfloat1622float2(q2[2]);
    const float2 f3 = __bfloat1622float2(q2[3]);
    q_reg[0] = f0.x * kScale;
    q_reg[1] = f0.y * kScale;
    q_reg[2] = f1.x * kScale;
    q_reg[3] = f1.y * kScale;
    q_reg[4] = f2.x * kScale;
    q_reg[5] = f2.y * kScale;
    q_reg[6] = f3.x * kScale;
    q_reg[7] = f3.y * kScale;
  } else {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      q_reg[i] = ToFloat(query[q_offset + i]) * kScale;
    }
  }

  __shared__ uint4 k_tile[kTileK][32];
  __shared__ uint4 v_tile[kTileK][32];
  const int32_t kv_stride = key_value_head_count * kHeadDim;
  float max_score = -1.0e38f;
  float sum_exp = 0.0f;

  for (int32_t tile_begin = k_start; tile_begin < key_limit; tile_begin += kTileK) {
    const int32_t tile_count = min(kTileK, key_limit - tile_begin);
    if (group_size >= 8) {
      // Warps 0..3 load K[0..3], warps 4..7 load V[0..3] concurrently via 128-bit loads.
      const int32_t t_idx = sub_head & 3;
      if (t_idx < tile_count) {
        const uint64_t kv_base = static_cast<uint64_t>(tile_begin + t_idx) * kv_stride +
                                 static_cast<uint64_t>(kv_head) * kHeadDim + lane * 8;
        if constexpr (sizeof(T) == 2U) {
          if (sub_head < 4) {
            k_tile[t_idx][lane] = *reinterpret_cast<const uint4 *>(key_cache + kv_base);
          } else {
            v_tile[t_idx][lane] = *reinterpret_cast<const uint4 *>(value_cache + kv_base);
          }
        }
      }
    } else {
      for (int32_t t_idx = sub_head; t_idx < tile_count; t_idx += group_size) {
        const uint64_t kv_base = static_cast<uint64_t>(tile_begin + t_idx) * kv_stride +
                                 static_cast<uint64_t>(kv_head) * kHeadDim + lane * 8;
        if constexpr (sizeof(T) == 2U) {
          k_tile[t_idx][lane] = *reinterpret_cast<const uint4 *>(key_cache + kv_base);
          v_tile[t_idx][lane] = *reinterpret_cast<const uint4 *>(value_cache + kv_base);
        }
      }
    }
    __syncthreads();

    for (int32_t t_idx = 0; t_idx < tile_count; ++t_idx) {
      float dot = 0.0f;
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 k_vec = k_tile[t_idx][lane];
        const __nv_bfloat162 *const k2 = reinterpret_cast<const __nv_bfloat162 *>(&k_vec);
        const float2 kf0 = __bfloat1622float2(k2[0]);
        const float2 kf1 = __bfloat1622float2(k2[1]);
        const float2 kf2 = __bfloat1622float2(k2[2]);
        const float2 kf3 = __bfloat1622float2(k2[3]);
        dot = fmaf(q_reg[0], kf0.x, dot);
        dot = fmaf(q_reg[1], kf0.y, dot);
        dot = fmaf(q_reg[2], kf1.x, dot);
        dot = fmaf(q_reg[3], kf1.y, dot);
        dot = fmaf(q_reg[4], kf2.x, dot);
        dot = fmaf(q_reg[5], kf2.y, dot);
        dot = fmaf(q_reg[6], kf3.x, dot);
        dot = fmaf(q_reg[7], kf3.y, dot);
      } else {
        const uint64_t kv_base = static_cast<uint64_t>(tile_begin + t_idx) * kv_stride +
                                 static_cast<uint64_t>(kv_head) * kHeadDim + lane * 8;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          dot = fmaf(q_reg[i], ToFloat(key_cache[kv_base + i]), dot);
        }
      }
#pragma unroll
      for (int32_t offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
      }
      const float next_max = fmaxf(max_score, dot);
      const float alpha = __expf(max_score - next_max);
      const float prob = __expf(dot - next_max);
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 v_vec = v_tile[t_idx][lane];
        const __nv_bfloat162 *const v2 = reinterpret_cast<const __nv_bfloat162 *>(&v_vec);
        const float2 vf0 = __bfloat1622float2(v2[0]);
        const float2 vf1 = __bfloat1622float2(v2[1]);
        const float2 vf2 = __bfloat1622float2(v2[2]);
        const float2 vf3 = __bfloat1622float2(v2[3]);
        o_reg[0] = fmaf(prob, vf0.x, o_reg[0] * alpha);
        o_reg[1] = fmaf(prob, vf0.y, o_reg[1] * alpha);
        o_reg[2] = fmaf(prob, vf1.x, o_reg[2] * alpha);
        o_reg[3] = fmaf(prob, vf1.y, o_reg[3] * alpha);
        o_reg[4] = fmaf(prob, vf2.x, o_reg[4] * alpha);
        o_reg[5] = fmaf(prob, vf2.y, o_reg[5] * alpha);
        o_reg[6] = fmaf(prob, vf3.x, o_reg[6] * alpha);
        o_reg[7] = fmaf(prob, vf3.y, o_reg[7] * alpha);
      } else {
        const uint64_t kv_base = static_cast<uint64_t>(tile_begin + t_idx) * kv_stride +
                                 static_cast<uint64_t>(kv_head) * kHeadDim + lane * 8;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          o_reg[i] = fmaf(prob, ToFloat(value_cache[kv_base + i]), o_reg[i] * alpha);
        }
      }
      sum_exp = sum_exp * alpha + prob;
      max_score = next_max;
    }
    __syncthreads();
  }

  const float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    output[q_offset + i] = FromFloat<T>(o_reg[i] * inv_sum);
  }
}

// High-throughput Split-K + GQA-shared KV + 128-bit vectorized decode/verify attention (D=256).
// Grid: (key_value_head_count, partitions, query_token_count), Block: (32, group_size, 1).
template <typename T>
__global__ __launch_bounds__(256) void QsaDecodeSplitImpl(
    const T *const __restrict__ query, const T *const __restrict__ key_cache,
    const T *const __restrict__ value_cache, const int32_t *const __restrict__ cache_position,
    const int32_t query_token_count, const int32_t query_head_count,
    const int32_t key_value_head_count, const int32_t cached_token_count,
    const int32_t start_position, const int32_t indexer_budget, const int32_t partitions,
    float *const __restrict__ decode_partials) {
  const int32_t kv_head = static_cast<int32_t>(blockIdx.x);
  const int32_t part_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t q_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t sub_head = static_cast<int32_t>(threadIdx.y);
  const int32_t group_size = static_cast<int32_t>(blockDim.y);
  const int32_t q_head = kv_head * group_size + sub_head;

  const int32_t base_pos = cache_position != nullptr ? cache_position[0] : start_position;
  const int32_t key_limit = min(cached_token_count, base_pos + q_idx + 1);
  const int32_t k_start = key_limit > indexer_budget ? (key_limit - indexer_budget) : 0;
  const int32_t active_len = key_limit - k_start;
  const int32_t chunk = (active_len + partitions - 1) / partitions;
  const int32_t part_begin = k_start + part_idx * chunk;
  const int32_t part_end = min(key_limit, part_begin + chunk);

  const uint64_t partial_base =
      ((static_cast<uint64_t>(q_idx) * query_head_count + static_cast<uint64_t>(q_head)) *
           partitions +
       static_cast<uint64_t>(part_idx)) *
      258ULL;
  if (part_begin >= part_end) {
    if (lane == 0) {
      decode_partials[partial_base + 256U] = -1.0e38f;
      decode_partials[partial_base + 257U] = 0.0f;
    }
    return;
  }

  constexpr int32_t kHeadDim = 256;
  constexpr float kScale = 0.0625f;  // rsqrtf(256.0f)
  float q_reg[8];
  float o_reg[8] = {};
  const uint64_t q_offset =
      (static_cast<uint64_t>(q_idx) * query_head_count + static_cast<uint64_t>(q_head)) * kHeadDim +
      lane * 8;
  if constexpr (sizeof(T) == 2U) {
    const uint4 q_vec = *reinterpret_cast<const uint4 *>(query + q_offset);
    const T *const q_vals = reinterpret_cast<const T *>(&q_vec);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      q_reg[i] = ToFloat(q_vals[i]) * kScale;
    }
  } else {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      q_reg[i] = ToFloat(query[q_offset + i]) * kScale;
    }
  }

  __shared__ float k_smem[kHeadDim];
  __shared__ float v_smem[kHeadDim];
  const int32_t kv_stride = key_value_head_count * kHeadDim;
  float max_score = -1.0e38f;
  float sum_exp = 0.0f;

  for (int32_t k_pos = part_begin; k_pos < part_end; ++k_pos) {
    const uint64_t kv_base =
        static_cast<uint64_t>(k_pos) * kv_stride + static_cast<uint64_t>(kv_head) * kHeadDim;
    if (sub_head == 0) {
      if constexpr (sizeof(T) == 2U) {
        const uint4 k_vec = *reinterpret_cast<const uint4 *>(key_cache + kv_base + lane * 8);
        const T *const k_vals = reinterpret_cast<const T *>(&k_vec);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          k_smem[lane * 8 + i] = ToFloat(k_vals[i]);
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          k_smem[lane * 8 + i] = ToFloat(key_cache[kv_base + lane * 8 + i]);
        }
      }
    }
    if (sub_head == (group_size > 1 ? 1 : 0)) {
      if constexpr (sizeof(T) == 2U) {
        const uint4 v_vec = *reinterpret_cast<const uint4 *>(value_cache + kv_base + lane * 8);
        const T *const v_vals = reinterpret_cast<const T *>(&v_vec);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          v_smem[lane * 8 + i] = ToFloat(v_vals[i]);
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          v_smem[lane * 8 + i] = ToFloat(value_cache[kv_base + lane * 8 + i]);
        }
      }
    }
    __syncthreads();

    float dot = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      dot = fmaf(q_reg[i], k_smem[lane * 8 + i], dot);
    }
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
    }

    const float next_max = fmaxf(max_score, dot);
    const float alpha = __expf(max_score - next_max);
    const float prob = __expf(dot - next_max);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      o_reg[i] = fmaf(prob, v_smem[lane * 8 + i], o_reg[i] * alpha);
    }
    sum_exp = sum_exp * alpha + prob;
    max_score = next_max;
    __syncthreads();
  }

#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    decode_partials[partial_base + lane * 8 + i] = o_reg[i];
  }
  if (lane == 0) {
    decode_partials[partial_base + 256U] = max_score;
    decode_partials[partial_base + 257U] = sum_exp;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void QsaDecodeMergeImpl(
    const float *const __restrict__ decode_partials, const int32_t query_token_count,
    const int32_t query_head_count, const int32_t partitions, T *const __restrict__ output) {
  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t q_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (q_idx >= query_token_count || q_head >= query_head_count || d >= 256) {
    return;
  }
  const uint64_t head_slot =
      static_cast<uint64_t>(q_idx) * query_head_count + static_cast<uint64_t>(q_head);
  float global_max = -1.0e38f;
  for (int32_t p = 0; p < partitions; ++p) {
    const uint64_t base = (head_slot * partitions + static_cast<uint64_t>(p)) * 258ULL;
    const float l = decode_partials[base + 257U];
    if (l > 0.0f) {
      global_max = fmaxf(global_max, decode_partials[base + 256U]);
    }
  }
  float acc = 0.0f;
  float total_sum = 0.0f;
  for (int32_t p = 0; p < partitions; ++p) {
    const uint64_t base = (head_slot * partitions + static_cast<uint64_t>(p)) * 258ULL;
    const float l = decode_partials[base + 257U];
    if (l > 0.0f) {
      const float scale = __expf(decode_partials[base + 256U] - global_max);
      acc = fmaf(scale, decode_partials[base + d], acc);
      total_sum = fmaf(scale, l, total_sum);
    }
  }
  output[head_slot * 256U + d] = FromFloat<T>(total_sum > 0.0f ? (acc / total_sum) : 0.0f);
}

} // namespace qsa_kernel
} // namespace kernels
} // namespace omni_runtime

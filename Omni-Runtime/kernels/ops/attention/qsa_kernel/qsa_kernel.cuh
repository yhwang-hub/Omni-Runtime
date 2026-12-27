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

// Stage-1 QSA Top-K Sparse Block Selection (supports up to 1M+ context via global workspace).
// Grid: (q_batch_count, 1, 1), Block: (256, 1, 1).
// Writes ascending compressed block indices into selected_blocks[(q_offset + local_q) * max_selected]
// and selected block count into selected_counts[q_offset + local_q] (0 means dense fallback).
template <typename T>
__global__ __launch_bounds__(256) void QsaSelectBlocksImpl(
    const float *const __restrict__ index_q, const float *const __restrict__ compressed_k_cache,
    const int32_t *const __restrict__ cache_position, const int32_t q_offset,
    const int32_t q_batch_count, const int32_t cached_token_count, const int32_t start_position,
    const int32_t index_n_heads, const int32_t index_head_dim, const int32_t indexer_budget,
    const int32_t compress_ratio, const int32_t max_comp_blocks, const int32_t max_selected_blocks,
    float *const __restrict__ block_scores_global, int32_t *const __restrict__ selected_blocks,
    int32_t *const __restrict__ selected_counts) {
  const int32_t local_q = static_cast<int32_t>(blockIdx.x);
  if (local_q >= q_batch_count) {
    return;
  }
  const int32_t q_idx = q_offset + local_q;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t base_pos = cache_position != nullptr ? cache_position[0] : start_position;
  const int32_t key_limit = min(cached_token_count, base_pos + q_idx + 1);
  constexpr int32_t kMaxIndexElems = 512;

  if (key_limit <= indexer_budget || index_q == nullptr || compressed_k_cache == nullptr ||
      compress_ratio < 2 || index_n_heads <= 0 || index_head_dim <= 0 ||
      index_n_heads * index_head_dim > kMaxIndexElems) {
    if (tid == 0) {
      selected_counts[q_idx] = 0;
    }
    return;
  }

  const int32_t num_comp_blocks = min(max_comp_blocks, key_limit / compress_ratio);
  const int32_t tail_tokens = key_limit - num_comp_blocks * compress_ratio;
  const int32_t budget_blocks = min(
      max_selected_blocks,
      min(num_comp_blocks, max(1, (indexer_budget - tail_tokens) / compress_ratio)));
  if (budget_blocks >= num_comp_blocks) {
    if (tid == 0) {
      selected_counts[q_idx] = 0;
    }
    return;
  }

  const int32_t sink_blocks = min(4, budget_blocks / 16);
  const int32_t local_blocks = min(256, max(1, budget_blocks / 2));
  const int32_t local_begin = max(sink_blocks, num_comp_blocks - local_blocks);
  const int32_t hist_count = local_begin - sink_blocks;
  const int32_t topk_hist = max(0, budget_blocks - sink_blocks - (num_comp_blocks - local_begin));

  __shared__ float q_idx_smem[kMaxIndexElems];
  __shared__ float minmax_smem[16];
  __shared__ int32_t count_smem[8];

  const int32_t index_elems = index_n_heads * index_head_dim;
  const uint64_t iq_base = static_cast<uint64_t>(q_idx) * static_cast<uint64_t>(index_elems);
  for (int32_t idx = tid; idx < index_elems; idx += 256) {
    q_idx_smem[idx] = index_q[iq_base + static_cast<uint64_t>(idx)];
  }
  __syncthreads();

  float *const scores =
      block_scores_global + static_cast<uint64_t>(local_q) * static_cast<uint64_t>(max_comp_blocks);
  const float idx_scale = rsqrtf(static_cast<float>(index_head_dim));
  float local_min = 1.0e30f;
  float local_max = -1.0e30f;
  const bool use_vec4_k =
      (index_head_dim & 3) == 0 && index_n_heads <= 8 &&
      (reinterpret_cast<uintptr_t>(compressed_k_cache) & 15U) == 0U;
  if (use_vec4_k) {
    const int32_t dim4 = index_head_dim >> 2;
    const float4 *const q_smem4 = reinterpret_cast<const float4 *>(q_idx_smem);
    for (int32_t b = sink_blocks + tid; b < local_begin; b += 256) {
      const float4 *const k_vec4 = reinterpret_cast<const float4 *>(
          compressed_k_cache + static_cast<uint64_t>(b) * static_cast<uint64_t>(index_head_dim));
      float dots[8] = {};
      for (int32_t d4 = 0; d4 < dim4; ++d4) {
        const float4 kv = k_vec4[d4];
#pragma unroll
        for (int32_t h = 0; h < 8; ++h) {
          if (h < index_n_heads) {
            const float4 qv = q_smem4[h * dim4 + d4];
            dots[h] = fmaf(qv.x, kv.x, dots[h]);
            dots[h] = fmaf(qv.y, kv.y, dots[h]);
            dots[h] = fmaf(qv.z, kv.z, dots[h]);
            dots[h] = fmaf(qv.w, kv.w, dots[h]);
          }
        }
      }
      float total_score = 0.0f;
#pragma unroll
      for (int32_t h = 0; h < 8; ++h) {
        if (h < index_n_heads) {
          total_score += fmaxf(0.0f, dots[h] * idx_scale);
        }
      }
      scores[b] = total_score;
      local_min = fminf(local_min, total_score);
      local_max = fmaxf(local_max, total_score);
    }
  } else {
    for (int32_t b = sink_blocks + tid; b < local_begin; b += 256) {
      const uint64_t k_base = static_cast<uint64_t>(b) * static_cast<uint64_t>(index_head_dim);
      float total_score = 0.0f;
      for (int32_t h = 0; h < index_n_heads; ++h) {
        const float *const qh = q_idx_smem + h * index_head_dim;
        float dot = 0.0f;
        for (int32_t d = 0; d < index_head_dim; ++d) {
          dot = fmaf(qh[d], compressed_k_cache[k_base + static_cast<uint64_t>(d)], dot);
        }
        total_score += fmaxf(0.0f, dot * idx_scale);
      }
      scores[b] = total_score;
      local_min = fminf(local_min, total_score);
      local_max = fmaxf(local_max, total_score);
    }
  }

  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  for (int32_t off = 16; off > 0; off >>= 1) {
    local_min = fminf(local_min, __shfl_xor_sync(0xFFFFFFFFU, local_min, off));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
  }
  if (lane == 0) {
    minmax_smem[warp] = local_min;
    minmax_smem[8 + warp] = local_max;
  }
  __syncthreads();
  if (tid == 0) {
    float gmin = 1.0e30f;
    float gmax = -1.0e30f;
    for (int32_t w = 0; w < 8; ++w) {
      gmin = fminf(gmin, minmax_smem[w]);
      gmax = fmaxf(gmax, minmax_smem[8 + w]);
    }
    minmax_smem[0] = gmin;
    minmax_smem[1] = gmax;
  }
  __syncthreads();

  float lo = minmax_smem[0];
  float hi = minmax_smem[1];
  if (topk_hist > 0 && hist_count > topk_hist && hi > lo) {
    for (int32_t iter = 0; iter < 20; ++iter) {
      const float mid = 0.5f * (lo + hi);
      int32_t cnt = 0;
      for (int32_t b = sink_blocks + tid; b < local_begin; b += 256) {
        if (scores[b] >= mid) {
          ++cnt;
        }
      }
      for (int32_t off = 16; off > 0; off >>= 1) {
        cnt += __shfl_xor_sync(0xFFFFFFFFU, cnt, off);
      }
      if (lane == 0) {
        count_smem[warp] = cnt;
      }
      __syncthreads();
      if (tid == 0) {
        int32_t total = 0;
        for (int32_t w = 0; w < 8; ++w) {
          total += count_smem[w];
        }
        count_smem[0] = total;
      }
      __syncthreads();
      if (count_smem[0] >= topk_hist) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
  }

  int32_t *const out_blocks =
      selected_blocks + static_cast<uint64_t>(q_idx) * static_cast<uint64_t>(max_selected_blocks);
  for (int32_t b = tid; b < sink_blocks; b += 256) {
    out_blocks[b] = b;
  }

  __shared__ int32_t s_ties_used;
  __shared__ int32_t s_picked;
  if (tid == 0) {
    s_ties_used = 0;
    s_picked = 0;
  }
  __syncthreads();

  if (topk_hist > 0 && hist_count > 0) {
    const float threshold = lo;
    int32_t strict_cnt = 0;
    for (int32_t b = sink_blocks + tid; b < local_begin; b += 256) {
      if (scores[b] > threshold) {
        ++strict_cnt;
      }
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
      strict_cnt += __shfl_xor_sync(0xFFFFFFFFU, strict_cnt, off);
    }
    if (lane == 0) {
      count_smem[warp] = strict_cnt;
    }
    __syncthreads();
    if (tid == 0) {
      int32_t total_strict = 0;
      for (int32_t w = 0; w < 8; ++w) {
        total_strict += count_smem[w];
      }
      count_smem[0] = max(0, topk_hist - total_strict);
    }
    __syncthreads();
    const int32_t tie_budget = count_smem[0];
    const uint32_t lower_mask = (1U << lane) - 1U;

    for (int32_t base = sink_blocks; base < local_begin; base += 256) {
      if (s_picked >= topk_hist) {
        break;
      }
      const int32_t b = base + tid;
      const bool valid = b < local_begin;
      const float sc = valid ? scores[b] : -1.0e30f;
      const bool is_strict = valid && (sc > threshold);
      const bool is_tie = valid && (sc == threshold);

      const uint32_t tie_mask = __ballot_sync(0xFFFFFFFFU, is_tie);
      const int32_t tie_in_warp = __popc(tie_mask & lower_mask);
      __syncthreads();
      if (lane == 0) {
        count_smem[warp] = __popc(tie_mask);
      }
      __syncthreads();
      int32_t tie_warp_off = 0;
      int32_t chunk_ties = 0;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        if (w < warp) {
          tie_warp_off += count_smem[w];
        }
        chunk_ties += count_smem[w];
      }
      const int32_t tie_global_rank = s_ties_used + tie_warp_off + tie_in_warp;
      const bool picked = is_strict || (is_tie && tie_global_rank < tie_budget);

      const uint32_t pick_mask = __ballot_sync(0xFFFFFFFFU, picked);
      const int32_t pick_in_warp = __popc(pick_mask & lower_mask);
      __syncthreads();
      if (lane == 0) {
        count_smem[warp] = __popc(pick_mask);
      }
      __syncthreads();
      int32_t pick_warp_off = 0;
      int32_t chunk_picks = 0;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        if (w < warp) {
          pick_warp_off += count_smem[w];
        }
        chunk_picks += count_smem[w];
      }
      const int32_t out_rank = s_picked + pick_warp_off + pick_in_warp;
      if (picked && out_rank < topk_hist) {
        out_blocks[sink_blocks + out_rank] = b;
      }
      __syncthreads();
      if (tid == 0) {
        s_ties_used += chunk_ties;
        s_picked = min(topk_hist, s_picked + chunk_picks);
      }
      __syncthreads();
    }
  }

  const int32_t local_out_base = sink_blocks + s_picked;
  const int32_t local_cnt = num_comp_blocks - local_begin;
  for (int32_t i = tid; i < local_cnt; i += 256) {
    out_blocks[local_out_base + i] = local_begin + i;
  }
  if (tid == 0) {
    selected_counts[q_idx] = local_out_base + local_cnt;
  }
}

// Multi-Query Shared-K Stage-1A scoring for M = 2..8 queries (index_n_heads <= 4).
// Streams compressed_k_cache ONCE via float4 across all M queries (up to 8x bandwidth reduction
// on 10K-20K+ speculative verify and chunked prefill).
// Grid: (min(64, ceil(max_comp_blocks/256)), 1, 1), Block: (256, 1, 1).
template <typename T>
__global__ __launch_bounds__(256) void QsaBatchScoreBlocksImpl(
    const float *const __restrict__ index_q, const float *const __restrict__ compressed_k_cache,
    const int32_t *const __restrict__ cache_position, const int32_t q_offset,
    const int32_t q_sub_offset, const int32_t q_sub_count, const int32_t cached_token_count,
    const int32_t start_position, const int32_t index_n_heads, const int32_t index_head_dim,
    const int32_t indexer_budget, const int32_t compress_ratio, const int32_t max_comp_blocks,
    const int32_t max_selected_blocks, float *const __restrict__ block_scores_global) {
  constexpr int32_t kMaxBatchQ = 8;
  constexpr int32_t kMaxIndexElems = 512;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t base_pos = cache_position != nullptr ? cache_position[0] : start_position;

  // Compute tight [min_sink, max_local_begin) union across the sub-batch; early exit for short ctx.
  const int32_t q_last = q_offset + q_sub_offset + q_sub_count - 1;
  const int32_t max_key_limit = min(cached_token_count, base_pos + q_last + 1);
  if (max_key_limit <= indexer_budget || index_q == nullptr || compressed_k_cache == nullptr ||
      compress_ratio < 2 || index_n_heads <= 0 || index_n_heads > 4 || index_head_dim <= 0 ||
      (index_head_dim & 3) != 0 || index_n_heads * index_head_dim > kMaxIndexElems ||
      q_sub_count <= 0 || q_sub_count > kMaxBatchQ) {
    return;
  }

  int32_t min_sink = max_comp_blocks;
  int32_t max_local_begin = 0;
  for (int32_t i = 0; i < q_sub_count; ++i) {
    const int32_t qi = q_offset + q_sub_offset + i;
    const int32_t kl = min(cached_token_count, base_pos + qi + 1);
    if (kl <= indexer_budget) {
      continue;
    }
    const int32_t ncb = min(max_comp_blocks, kl / compress_ratio);
    const int32_t tail = kl - ncb * compress_ratio;
    const int32_t bb =
        min(max_selected_blocks, min(ncb, max(1, (indexer_budget - tail) / compress_ratio)));
    if (bb >= ncb) {
      continue;
    }
    const int32_t sb = min(4, bb / 16);
    const int32_t lb = min(256, max(1, bb / 2));
    const int32_t lbegin = max(sb, ncb - lb);
    min_sink = min(min_sink, sb);
    max_local_begin = max(max_local_begin, lbegin);
  }
  if (min_sink >= max_local_begin) {
    return;
  }

  __shared__ float q_smem[kMaxBatchQ][kMaxIndexElems];
  const int32_t index_elems = index_n_heads * index_head_dim;
  const int32_t total_q_elems = q_sub_count * index_elems;
  for (int32_t idx = tid; idx < total_q_elems; idx += 256) {
    const int32_t qi = idx / index_elems;
    const int32_t el = idx % index_elems;
    const int32_t g_q = q_offset + q_sub_offset + qi;
    q_smem[qi][el] = index_q[static_cast<uint64_t>(g_q) * static_cast<uint64_t>(index_elems) + el];
  }
  __syncthreads();

  const int32_t dim4 = index_head_dim >> 2;
  const float idx_scale = rsqrtf(static_cast<float>(index_head_dim));
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;
  const int32_t b_start = min_sink + static_cast<int32_t>(blockIdx.x) * 256 + tid;

  for (int32_t b = b_start; b < max_local_begin; b += stride) {
    const float4 *const k_vec4 = reinterpret_cast<const float4 *>(
        compressed_k_cache + static_cast<uint64_t>(b) * static_cast<uint64_t>(index_head_dim));
    float dots[kMaxBatchQ][4] = {};
    for (int32_t d4 = 0; d4 < dim4; ++d4) {
      const float4 kv = k_vec4[d4];
      for (int32_t qi = 0; qi < q_sub_count; ++qi) {
        const float4 *const q4 = reinterpret_cast<const float4 *>(q_smem[qi]);
#pragma unroll
        for (int32_t h = 0; h < 4; ++h) {
          if (h < index_n_heads) {
            const float4 qv = q4[h * dim4 + d4];
            dots[qi][h] = fmaf(qv.x, kv.x, dots[qi][h]);
            dots[qi][h] = fmaf(qv.y, kv.y, dots[qi][h]);
            dots[qi][h] = fmaf(qv.z, kv.z, dots[qi][h]);
            dots[qi][h] = fmaf(qv.w, kv.w, dots[qi][h]);
          }
        }
      }
    }
    for (int32_t qi = 0; qi < q_sub_count; ++qi) {
      float total_score = 0.0f;
#pragma unroll
      for (int32_t h = 0; h < 4; ++h) {
        if (h < index_n_heads) {
          total_score += fmaxf(0.0f, dots[qi][h] * idx_scale);
        }
      }
      const uint64_t row_off =
          static_cast<uint64_t>(q_sub_offset + qi) * static_cast<uint64_t>(max_comp_blocks);
      block_scores_global[row_off + static_cast<uint64_t>(b)] = total_score;
    }
  }
}

// Stage-1B: Selects ascending Top-K blocks per query from precomputed block_scores_global.
// Grid: (q_batch_count, 1, 1), Block: (256, 1, 1).
template <typename T>
__global__ __launch_bounds__(256) void QsaSelectFromScoresImpl(
    const int32_t *const __restrict__ cache_position, const int32_t q_offset,
    const int32_t q_batch_count, const int32_t cached_token_count, const int32_t start_position,
    const int32_t indexer_budget, const int32_t compress_ratio, const int32_t max_comp_blocks,
    const int32_t max_selected_blocks, const float *const __restrict__ block_scores_global,
    int32_t *const __restrict__ selected_blocks, int32_t *const __restrict__ selected_counts) {
  const int32_t local_q = static_cast<int32_t>(blockIdx.x);
  if (local_q >= q_batch_count) {
    return;
  }
  const int32_t q_idx = q_offset + local_q;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t base_pos = cache_position != nullptr ? cache_position[0] : start_position;
  const int32_t key_limit = min(cached_token_count, base_pos + q_idx + 1);

  if (key_limit <= indexer_budget || compress_ratio < 2) {
    if (tid == 0) {
      selected_counts[q_idx] = 0;
    }
    return;
  }
  const int32_t num_comp_blocks = min(max_comp_blocks, key_limit / compress_ratio);
  const int32_t tail_tokens = key_limit - num_comp_blocks * compress_ratio;
  const int32_t budget_blocks = min(
      max_selected_blocks,
      min(num_comp_blocks, max(1, (indexer_budget - tail_tokens) / compress_ratio)));
  if (budget_blocks >= num_comp_blocks) {
    if (tid == 0) {
      selected_counts[q_idx] = 0;
    }
    return;
  }

  const int32_t sink_blocks = min(4, budget_blocks / 16);
  const int32_t local_blocks = min(256, max(1, budget_blocks / 2));
  const int32_t local_begin = max(sink_blocks, num_comp_blocks - local_blocks);
  const int32_t hist_count = local_begin - sink_blocks;
  const int32_t topk_hist = max(0, budget_blocks - sink_blocks - (num_comp_blocks - local_begin));

  __shared__ float minmax_smem[16];
  __shared__ int32_t count_smem[8];

  const float *const scores =
      block_scores_global + static_cast<uint64_t>(local_q) * static_cast<uint64_t>(max_comp_blocks);
  float local_min = 1.0e30f;
  float local_max = -1.0e30f;
  for (int32_t b = sink_blocks + tid; b < local_begin; b += 256) {
    const float sc = scores[b];
    local_min = fminf(local_min, sc);
    local_max = fmaxf(local_max, sc);
  }

  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  for (int32_t off = 16; off > 0; off >>= 1) {
    local_min = fminf(local_min, __shfl_xor_sync(0xFFFFFFFFU, local_min, off));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
  }
  if (lane == 0) {
    minmax_smem[warp] = local_min;
    minmax_smem[8 + warp] = local_max;
  }
  __syncthreads();
  if (tid == 0) {
    float gmin = 1.0e30f;
    float gmax = -1.0e30f;
    for (int32_t w = 0; w < 8; ++w) {
      gmin = fminf(gmin, minmax_smem[w]);
      gmax = fmaxf(gmax, minmax_smem[8 + w]);
    }
    minmax_smem[0] = gmin;
    minmax_smem[1] = gmax;
  }
  __syncthreads();

  float lo = minmax_smem[0];
  float hi = minmax_smem[1];
  if (topk_hist > 0 && hist_count > topk_hist && hi > lo) {
    for (int32_t iter = 0; iter < 20; ++iter) {
      const float mid = 0.5f * (lo + hi);
      int32_t cnt = 0;
      for (int32_t b = sink_blocks + tid; b < local_begin; b += 256) {
        if (scores[b] >= mid) {
          ++cnt;
        }
      }
      for (int32_t off = 16; off > 0; off >>= 1) {
        cnt += __shfl_xor_sync(0xFFFFFFFFU, cnt, off);
      }
      if (lane == 0) {
        count_smem[warp] = cnt;
      }
      __syncthreads();
      if (tid == 0) {
        int32_t total = 0;
        for (int32_t w = 0; w < 8; ++w) {
          total += count_smem[w];
        }
        count_smem[0] = total;
      }
      __syncthreads();
      if (count_smem[0] >= topk_hist) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
  }

  int32_t *const out_blocks =
      selected_blocks + static_cast<uint64_t>(q_idx) * static_cast<uint64_t>(max_selected_blocks);
  for (int32_t b = tid; b < sink_blocks; b += 256) {
    out_blocks[b] = b;
  }

  __shared__ int32_t s_ties_used;
  __shared__ int32_t s_picked;
  if (tid == 0) {
    s_ties_used = 0;
    s_picked = 0;
  }
  __syncthreads();

  if (topk_hist > 0 && hist_count > 0) {
    const float threshold = lo;
    int32_t strict_cnt = 0;
    for (int32_t b = sink_blocks + tid; b < local_begin; b += 256) {
      if (scores[b] > threshold) {
        ++strict_cnt;
      }
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
      strict_cnt += __shfl_xor_sync(0xFFFFFFFFU, strict_cnt, off);
    }
    if (lane == 0) {
      count_smem[warp] = strict_cnt;
    }
    __syncthreads();
    if (tid == 0) {
      int32_t total_strict = 0;
      for (int32_t w = 0; w < 8; ++w) {
        total_strict += count_smem[w];
      }
      count_smem[0] = max(0, topk_hist - total_strict);
    }
    __syncthreads();
    const int32_t tie_budget = count_smem[0];
    const uint32_t lower_mask = (1U << lane) - 1U;

    for (int32_t base = sink_blocks; base < local_begin; base += 256) {
      if (s_picked >= topk_hist) {
        break;
      }
      const int32_t b = base + tid;
      const bool valid = b < local_begin;
      const float sc = valid ? scores[b] : -1.0e30f;
      const bool is_strict = valid && (sc > threshold);
      const bool is_tie = valid && (sc == threshold);

      const uint32_t tie_mask = __ballot_sync(0xFFFFFFFFU, is_tie);
      const int32_t tie_in_warp = __popc(tie_mask & lower_mask);
      __syncthreads();
      if (lane == 0) {
        count_smem[warp] = __popc(tie_mask);
      }
      __syncthreads();
      int32_t tie_warp_off = 0;
      int32_t chunk_ties = 0;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        if (w < warp) {
          tie_warp_off += count_smem[w];
        }
        chunk_ties += count_smem[w];
      }
      const int32_t tie_global_rank = s_ties_used + tie_warp_off + tie_in_warp;
      const bool picked = is_strict || (is_tie && tie_global_rank < tie_budget);

      const uint32_t pick_mask = __ballot_sync(0xFFFFFFFFU, picked);
      const int32_t pick_in_warp = __popc(pick_mask & lower_mask);
      __syncthreads();
      if (lane == 0) {
        count_smem[warp] = __popc(pick_mask);
      }
      __syncthreads();
      int32_t pick_warp_off = 0;
      int32_t chunk_picks = 0;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        if (w < warp) {
          pick_warp_off += count_smem[w];
        }
        chunk_picks += count_smem[w];
      }
      const int32_t out_rank = s_picked + pick_warp_off + pick_in_warp;
      if (picked && out_rank < topk_hist) {
        out_blocks[sink_blocks + out_rank] = b;
      }
      __syncthreads();
      if (tid == 0) {
        s_ties_used += chunk_ties;
        s_picked = min(topk_hist, s_picked + chunk_picks);
      }
      __syncthreads();
    }
  }

  const int32_t local_out_base = sink_blocks + s_picked;
  const int32_t local_cnt = num_comp_blocks - local_begin;
  for (int32_t i = tid; i < local_cnt; i += 256) {
    out_blocks[local_out_base + i] = local_begin + i;
  }
  if (tid == 0) {
    selected_counts[q_idx] = local_out_base + local_cnt;
  }
}

__device__ __forceinline__ int32_t QsaMapLogicalKeyPos(
    const int32_t logical_idx, const int32_t selected_block_count, const int32_t compress_ratio,
    const int32_t tail_base, const int32_t dense_k_start,
    const int32_t *const __restrict__ selected_blocks) {
  if (selected_block_count <= 0 || selected_blocks == nullptr) {
    return dense_k_start + logical_idx;
  }
  const int32_t comp_tokens = selected_block_count * compress_ratio;
  if (logical_idx < comp_tokens) {
    const int32_t blk = selected_blocks[logical_idx / compress_ratio];
    return blk * compress_ratio + (logical_idx % compress_ratio);
  }
  return tail_base + (logical_idx - comp_tokens);
}

// QSA Sparse GQA Attention (Stage-2 generic fallback).
// Grid: (query_token_count, query_head_count, 1), Block: (256, 1, 1).
template <typename T>
__global__ void QsaSparseAttentionImpl(
    const T *const __restrict__ query, const T *const __restrict__ key_cache,
    const T *const __restrict__ value_cache, const int32_t *const __restrict__ cache_position,
    const int32_t *const __restrict__ selected_blocks_all,
    const int32_t *const __restrict__ selected_counts, const int32_t query_token_count,
    const int32_t query_head_count, const int32_t key_value_head_count,
    const int32_t cached_token_count, const int32_t start_position, const int32_t head_dim,
    const int32_t indexer_budget, const int32_t compress_ratio, const int32_t max_selected_blocks,
    T *const __restrict__ output) {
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

  const int32_t selected_block_count = selected_counts != nullptr ? selected_counts[q_idx] : 0;
  const int32_t *const selected_blocks =
      selected_blocks_all != nullptr
          ? (selected_blocks_all +
             static_cast<uint64_t>(q_idx) * static_cast<uint64_t>(max_selected_blocks))
          : nullptr;
  const int32_t dense_k_start = key_limit > indexer_budget ? (key_limit - indexer_budget) : 0;
  const int32_t tail_base =
      compress_ratio > 0 ? (key_limit / compress_ratio) * compress_ratio : key_limit;
  const int32_t active_len = selected_block_count > 0
                                 ? (selected_block_count * compress_ratio + (key_limit - tail_base))
                                 : (key_limit - dense_k_start);

  float out_acc = 0.0f;
  float max_score = -1.0e38f;
  float sum_exp = 0.0f;

  for (int32_t idx = 0; idx < active_len; ++idx) {
    const int32_t k_pos = QsaMapLogicalKeyPos(idx, selected_block_count, compress_ratio, tail_base,
                                              dense_k_start, selected_blocks);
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

// High-throughput Prefill GQA Attention (D=256, group_size <= 8) reading Stage-1 sparse blocks.
// Grid: (query_token_count, key_value_head_count, 1), Block: (32, group_size, 1).
template <typename T>
__global__ __launch_bounds__(256) void QsaPrefillGqaImpl(
    const T *const __restrict__ query, const T *const __restrict__ key_cache,
    const T *const __restrict__ value_cache, const int32_t *const __restrict__ cache_position,
    const int32_t *const __restrict__ selected_blocks_all,
    const int32_t *const __restrict__ selected_counts, const int32_t query_token_count,
    const int32_t query_head_count, const int32_t key_value_head_count,
    const int32_t cached_token_count, const int32_t start_position, const int32_t indexer_budget,
    const int32_t compress_ratio, const int32_t max_selected_blocks,
    T *const __restrict__ output) {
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
  const int32_t selected_block_count = selected_counts != nullptr ? selected_counts[q_idx] : 0;
  const int32_t *const selected_blocks =
      selected_blocks_all != nullptr
          ? (selected_blocks_all +
             static_cast<uint64_t>(q_idx) * static_cast<uint64_t>(max_selected_blocks))
          : nullptr;
  const int32_t dense_k_start = key_limit > indexer_budget ? (key_limit - indexer_budget) : 0;
  const int32_t tail_base =
      compress_ratio > 0 ? (key_limit / compress_ratio) * compress_ratio : key_limit;
  const int32_t active_len = selected_block_count > 0
                                 ? (selected_block_count * compress_ratio + (key_limit - tail_base))
                                 : (key_limit - dense_k_start);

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

  for (int32_t tile_begin = 0; tile_begin < active_len; tile_begin += kTileK) {
    const int32_t tile_count = min(kTileK, active_len - tile_begin);
    if (group_size >= 8) {
      const int32_t t_idx = sub_head & 3;
      if (t_idx < tile_count) {
        const int32_t k_pos = QsaMapLogicalKeyPos(tile_begin + t_idx, selected_block_count,
                                                  compress_ratio, tail_base, dense_k_start,
                                                  selected_blocks);
        const uint64_t kv_base = static_cast<uint64_t>(k_pos) * kv_stride +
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
        const int32_t k_pos = QsaMapLogicalKeyPos(tile_begin + t_idx, selected_block_count,
                                                  compress_ratio, tail_base, dense_k_start,
                                                  selected_blocks);
        const uint64_t kv_base = static_cast<uint64_t>(k_pos) * kv_stride +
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
        const int32_t k_pos = QsaMapLogicalKeyPos(tile_begin + t_idx, selected_block_count,
                                                  compress_ratio, tail_base, dense_k_start,
                                                  selected_blocks);
        const uint64_t kv_base = static_cast<uint64_t>(k_pos) * kv_stride +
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
        const int32_t k_pos = QsaMapLogicalKeyPos(tile_begin + t_idx, selected_block_count,
                                                  compress_ratio, tail_base, dense_k_start,
                                                  selected_blocks);
        const uint64_t kv_base = static_cast<uint64_t>(k_pos) * kv_stride +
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

// High-throughput Split-K + GQA-shared KV decode/verify attention (D=256) reading Stage-1 blocks.
// Grid: (key_value_head_count, partitions, query_token_count), Block: (32, group_size, 1).
template <typename T>
__global__ __launch_bounds__(256) void QsaDecodeSplitImpl(
    const T *const __restrict__ query, const T *const __restrict__ key_cache,
    const T *const __restrict__ value_cache, const int32_t *const __restrict__ cache_position,
    const int32_t *const __restrict__ selected_blocks_all,
    const int32_t *const __restrict__ selected_counts, const int32_t query_token_count,
    const int32_t query_head_count, const int32_t key_value_head_count,
    const int32_t cached_token_count, const int32_t start_position, const int32_t indexer_budget,
    const int32_t compress_ratio, const int32_t max_selected_blocks, const int32_t partitions,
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
  const int32_t selected_block_count = selected_counts != nullptr ? selected_counts[q_idx] : 0;
  const int32_t *const selected_blocks =
      selected_blocks_all != nullptr
          ? (selected_blocks_all +
             static_cast<uint64_t>(q_idx) * static_cast<uint64_t>(max_selected_blocks))
          : nullptr;
  const int32_t dense_k_start = key_limit > indexer_budget ? (key_limit - indexer_budget) : 0;
  const int32_t tail_base =
      compress_ratio > 0 ? (key_limit / compress_ratio) * compress_ratio : key_limit;
  const int32_t active_len = selected_block_count > 0
                                 ? (selected_block_count * compress_ratio + (key_limit - tail_base))
                                 : (key_limit - dense_k_start);
  const int32_t chunk = (active_len + partitions - 1) / partitions;
  const int32_t part_begin = part_idx * chunk;
  const int32_t part_end = min(active_len, part_begin + chunk);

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
  constexpr int32_t kTileK = 4;
  constexpr float kScale = 0.0625f;  // rsqrtf(256.0f)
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
  } else if constexpr (sizeof(T) == 2U) {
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

  __shared__ uint4 k_tile[kTileK][32];
  __shared__ uint4 v_tile[kTileK][32];
  const int32_t kv_stride = key_value_head_count * kHeadDim;
  float max_score = -1.0e38f;
  float sum_exp = 0.0f;

  for (int32_t tile_begin = part_begin; tile_begin < part_end; tile_begin += kTileK) {
    const int32_t tile_count = min(kTileK, part_end - tile_begin);
    if constexpr (sizeof(T) == 2U) {
      if (group_size >= 8) {
        const int32_t t_idx = sub_head & 3;
        if (t_idx < tile_count) {
          const int32_t k_pos = QsaMapLogicalKeyPos(tile_begin + t_idx, selected_block_count,
                                                    compress_ratio, tail_base, dense_k_start,
                                                    selected_blocks);
          const uint64_t kv_base = static_cast<uint64_t>(k_pos) * kv_stride +
                                   static_cast<uint64_t>(kv_head) * kHeadDim + lane * 8;
          if (sub_head < 4) {
            k_tile[t_idx][lane] = *reinterpret_cast<const uint4 *>(key_cache + kv_base);
          } else {
            v_tile[t_idx][lane] = *reinterpret_cast<const uint4 *>(value_cache + kv_base);
          }
        }
      } else {
        for (int32_t t_idx = sub_head; t_idx < tile_count; t_idx += group_size) {
          const int32_t k_pos = QsaMapLogicalKeyPos(tile_begin + t_idx, selected_block_count,
                                                    compress_ratio, tail_base, dense_k_start,
                                                    selected_blocks);
          const uint64_t kv_base = static_cast<uint64_t>(k_pos) * kv_stride +
                                   static_cast<uint64_t>(kv_head) * kHeadDim + lane * 8;
          k_tile[t_idx][lane] = *reinterpret_cast<const uint4 *>(key_cache + kv_base);
          v_tile[t_idx][lane] = *reinterpret_cast<const uint4 *>(value_cache + kv_base);
        }
      }
      __syncthreads();
    }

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
      } else if constexpr (sizeof(T) == 2U) {
        const uint4 k_vec = k_tile[t_idx][lane];
        const T *const k_vals = reinterpret_cast<const T *>(&k_vec);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          dot = fmaf(q_reg[i], ToFloat(k_vals[i]), dot);
        }
      } else {
        const int32_t k_pos = QsaMapLogicalKeyPos(tile_begin + t_idx, selected_block_count,
                                                  compress_ratio, tail_base, dense_k_start,
                                                  selected_blocks);
        const uint64_t kv_base = static_cast<uint64_t>(k_pos) * kv_stride +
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
      } else if constexpr (sizeof(T) == 2U) {
        const uint4 v_vec = v_tile[t_idx][lane];
        const T *const v_vals = reinterpret_cast<const T *>(&v_vec);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          o_reg[i] = fmaf(prob, ToFloat(v_vals[i]), o_reg[i] * alpha);
        }
      } else {
        const int32_t k_pos = QsaMapLogicalKeyPos(tile_begin + t_idx, selected_block_count,
                                                  compress_ratio, tail_base, dense_k_start,
                                                  selected_blocks);
        const uint64_t kv_base = static_cast<uint64_t>(k_pos) * kv_stride +
                                 static_cast<uint64_t>(kv_head) * kHeadDim + lane * 8;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          o_reg[i] = fmaf(prob, ToFloat(value_cache[kv_base + i]), o_reg[i] * alpha);
        }
      }
      sum_exp = sum_exp * alpha + prob;
      max_score = next_max;
    }
    if constexpr (sizeof(T) == 2U) {
      __syncthreads();
    }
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
  double global_max = -1.0e38;
  for (int32_t p = 0; p < partitions; ++p) {
    const uint64_t base = (head_slot * partitions + static_cast<uint64_t>(p)) * 258ULL;
    const float l = decode_partials[base + 257U];
    if (l > 0.0f) {
      global_max = fmax(global_max, static_cast<double>(decode_partials[base + 256U]));
    }
  }
  double acc = 0.0;
  double total_sum = 0.0;
  for (int32_t p = 0; p < partitions; ++p) {
    const uint64_t base = (head_slot * partitions + static_cast<uint64_t>(p)) * 258ULL;
    const float l = decode_partials[base + 257U];
    if (l > 0.0f) {
      const double scale = exp(static_cast<double>(decode_partials[base + 256U]) - global_max);
      acc = fma(scale, static_cast<double>(decode_partials[base + d]), acc);
      total_sum = fma(scale, static_cast<double>(l), total_sum);
    }
  }
  output[head_slot * 256U + d] =
      FromFloat<T>(total_sum > 0.0 ? static_cast<float>(acc / total_sum) : 0.0f);
}

} // namespace qsa_kernel
} // namespace kernels
} // namespace omni_runtime

#pragma once

#include <cfloat>
#include <cstdint>

#include <cuda_bf16.h>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace dflash2_kernel {

constexpr int32_t kTopK = 16;
constexpr int32_t kTopkChunkSize = 256;

// Grouped dynamic depthwise K-tap causal convolution across one DFlash2 block.
// coeff layout: [block_size, 2, taps, num_groups]
// base_kernel layout: [2, taps, hidden_size] (F32)
template <typename T>
__global__ void DFlashGroupedConvImpl(const T *const __restrict__ input,
                                      const T *const __restrict__ coeff,
                                      const float *const __restrict__ base_kernel,
                                      const int32_t block_size, const int32_t hidden_size,
                                      const int32_t group_size, const int32_t taps,
                                      const int32_t side, T *const __restrict__ output) {
  const uint64_t total = static_cast<uint64_t>(block_size) * hidden_size;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int32_t t = static_cast<int32_t>(idx / static_cast<uint64_t>(hidden_size));
  const int32_t d = static_cast<int32_t>(idx % static_cast<uint64_t>(hidden_size));
  const int32_t num_groups = hidden_size / group_size;
  const int32_t g = d / group_size;

  float acc = 0.0F;
  for (int32_t tap = 0; tap < taps; ++tap) {
    if (t < tap) {
      break;
    }
    const int32_t base_idx = (side * taps + tap) * hidden_size + d;
    const int32_t coeff_idx = ((t * 2 + side) * taps + tap) * num_groups + g;
    const float w = base_kernel[base_idx] + ToFloat(coeff[coeff_idx]);
    const float x = ToFloat(input[static_cast<uint64_t>(t - tap) * hidden_size + d]);
    acc = fmaf(w, x, acc);
  }
  output[idx] = FromFloat<T>(acc);
}

// Stage 1: Per-256-chunk max of logits[row, :] for fast top-16 candidate filtering.
template <typename T>
__global__ __launch_bounds__(256) void DFlash2ChunkMaxImpl(
    const T *const __restrict__ logits, const int32_t vocab_size, const int32_t num_chunks,
    float *const __restrict__ chunk_max) {
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t col = chunk * kTopkChunkSize + tid;
  float val = -FLT_MAX;
  if (col < vocab_size) {
    val = ToFloat(logits[static_cast<uint64_t>(row) * vocab_size + col]);
  }
  __shared__ float warp_max[8];
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, offset));
  }
  if (lane == 0) {
    warp_max[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float v = lane < 8 ? warp_max[lane] : -FLT_MAX;
#pragma unroll
    for (int32_t offset = 4; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    if (lane == 0) {
      chunk_max[static_cast<uint64_t>(row) * num_chunks + chunk] = v;
    }
  }
}

// Stage 2: Exact Top-16 candidate selection per draft slot using chunk-max pruning.
template <typename T>
__global__ __launch_bounds__(256) void DFlash2SelectTop16Impl(
    const T *const __restrict__ logits, const float *const __restrict__ chunk_max,
    const int32_t vocab_size, const int32_t num_chunks, int32_t *const __restrict__ cand_ids,
    float *const __restrict__ cand_vals) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float *const row_cmax = chunk_max + static_cast<uint64_t>(row) * num_chunks;
  const T *const row_logits = logits + static_cast<uint64_t>(row) * vocab_size;

  // Find the 16th-largest chunk max on thread 0 (num_chunks ~= 970 -> < 5 us).
  __shared__ float threshold;
  __shared__ int32_t top_ids[kTopK];
  __shared__ float top_vals[kTopK];
  if (tid == 0) {
    float best16[kTopK];
    for (int32_t i = 0; i < kTopK; ++i) {
      best16[i] = -FLT_MAX;
    }
    for (int32_t c = 0; c < num_chunks; ++c) {
      const float v = row_cmax[c];
      if (v > best16[kTopK - 1]) {
        int32_t pos = kTopK - 1;
        while (pos > 0 && v > best16[pos - 1]) {
          best16[pos] = best16[pos - 1];
          --pos;
        }
        best16[pos] = v;
      }
    }
    threshold = best16[kTopK - 1];
    for (int32_t i = 0; i < kTopK; ++i) {
      top_ids[i] = 0;
      top_vals[i] = -FLT_MAX;
    }
  }
  __syncthreads();

  // Scan qualifying chunks in parallel and merge thread-local top-16 into shared memory.
  float local_vals[kTopK];
  int32_t local_ids[kTopK];
  for (int32_t i = 0; i < kTopK; ++i) {
    local_vals[i] = -FLT_MAX;
    local_ids[i] = 0;
  }
  const float thresh = threshold;
  for (int32_t c = 0; c < num_chunks; ++c) {
    if (row_cmax[c] < thresh) {
      continue;
    }
    const int32_t col = c * kTopkChunkSize + tid;
    if (col < vocab_size) {
      const float v = ToFloat(row_logits[col]);
      if (v > local_vals[kTopK - 1]) {
        int32_t pos = kTopK - 1;
        while (pos > 0 && v > local_vals[pos - 1]) {
          local_vals[pos] = local_vals[pos - 1];
          local_ids[pos] = local_ids[pos - 1];
          --pos;
        }
        local_vals[pos] = v;
        local_ids[pos] = col;
      }
    }
  }

  // Merge across 256 threads via 16 warp-level max-extract iterations.
  __shared__ float warp_v[8];
  __shared__ int32_t warp_i[8];
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  int32_t cursor = 0;

  for (int32_t k = 0; k < kTopK; ++k) {
    float cur_v = cursor < kTopK ? local_vals[cursor] : -FLT_MAX;
    int32_t cur_i = cursor < kTopK ? local_ids[cursor] : 0;
    float wv = cur_v;
    int32_t wi = cur_i;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFU, wv, offset);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, wi, offset);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      warp_v[warp] = wv;
      warp_i[warp] = wi;
    }
    __syncthreads();
    if (warp == 0) {
      float bv = lane < 8 ? warp_v[lane] : -FLT_MAX;
      int32_t bi = lane < 8 ? warp_i[lane] : 0;
#pragma unroll
      for (int32_t offset = 4; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFU, bv, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, bi, offset);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        top_vals[k] = bv;
        top_ids[k] = bi;
      }
    }
    __syncthreads();
    if (cursor < kTopK && cur_i == top_ids[k] && cur_v == top_vals[k]) {
      ++cursor;
    }
  }

  if (tid < kTopK) {
    cand_ids[static_cast<uint64_t>(row) * kTopK + tid] = top_ids[tid];
    cand_vals[static_cast<uint64_t>(row) * kTopK + tid] = top_vals[tid];
  }
}

// Stage 3: Greedy lattice walk over top-16 candidates using predecessor/successor codebooks.
// Grid: (1, 1, 1), Block: (256, 1, 1).
template <typename T>
__global__ __launch_bounds__(256) void DFlash2GreedyWalkImpl(
    const int32_t *const __restrict__ cand_ids, const float *const __restrict__ cand_vals,
    const T *const __restrict__ hidden_proj, const __nv_bfloat16 *const __restrict__ pred_codebook,
    const __nv_bfloat16 *const __restrict__ succ_codebook,
    const int32_t *const __restrict__ anchor_token, const int32_t draft_rows, const int32_t rank,
    int32_t *const __restrict__ output) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ float warp_sum[32];
  __shared__ int32_t prev_tok;

  if (tid == 0) {
    prev_tok = *anchor_token;
  }
  __syncthreads();

  for (int32_t e = 0; e < draft_rows; ++e) {
    const int32_t p_tok = prev_tok;
    const uint64_t p_off = static_cast<uint64_t>(p_tok) * rank;
    const uint64_t h_off = static_cast<uint64_t>(e) * rank;
    float q_val = 0.0F;
    if (tid < rank) {
      q_val = ToFloat(pred_codebook[p_off + tid]) * ToFloat(hidden_proj[h_off + tid]);
    }

    float best_score = -FLT_MAX;
    int32_t best_tok = cand_ids[e * kTopK];
    for (int32_t c = 0; c < kTopK; ++c) {
      const int32_t c_tok = cand_ids[e * kTopK + c];
      float prod = 0.0F;
      if (tid < rank) {
        prod = q_val * ToFloat(succ_codebook[static_cast<uint64_t>(c_tok) * rank + tid]);
      }
      const float edge_score = BlockReduceSum(prod, warp_sum);
      if (tid == 0) {
        const float total_score = cand_vals[e * kTopK + c] + edge_score;
        if (total_score > best_score) {
          best_score = total_score;
          best_tok = c_tok;
        }
      }
    }
    if (tid == 0) {
      output[e] = best_tok;
      prev_tok = best_tok;
    }
    __syncthreads();
  }
}

} // namespace dflash2_kernel
} // namespace kernels
} // namespace omni_runtime

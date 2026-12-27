#pragma once

#include <cfloat>
#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace masked_top_p_sample_kernel {

constexpr int32_t kNucleusCap = 128;

__device__ __forceinline__ bool IsMaskedId(const int32_t token_id, const int32_t masked_eos_id,
                                           const int32_t mask_start_0, const int32_t mask_end_0,
                                           const int32_t mask_start_1, const int32_t mask_end_1) {
  return (masked_eos_id >= 0 && token_id == masked_eos_id) ||
         (token_id >= mask_start_0 && token_id < mask_end_0) ||
         (token_id >= mask_start_1 && token_id < mask_end_1);
}

__device__ __forceinline__ float HashUniform01(const uint64_t seed, const int32_t step,
                                               const int32_t stream_id) {
  uint64_t x =
      seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(stream_id)) * 0x9E3779B97F4A7C15ULL) ^
      (static_cast<uint64_t>(static_cast<uint32_t>(step)) * 0xBF58476D1CE4E5B9ULL);
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31U);
  // Map top 24 bits to [0, 1).
  return static_cast<float>(x >> 40U) * (1.0F / 16777216.0F);
}

__device__ __forceinline__ bool IsTokenPresent(const int32_t col,
                                               const uint8_t *const __restrict__ present_tokens,
                                               const int32_t *const __restrict__ prior_drafts,
                                               const int32_t prior_draft_count) {
  if (present_tokens != nullptr && present_tokens[col] != 0U) {
    return true;
  }
  for (int32_t i = 0; i < prior_draft_count; ++i) {
    if (prior_drafts[i] == col) {
      return true;
    }
  }
  return false;
}

// GPU-resident masked greedy / top-k / top-p sampler with optional presence_penalty and
// unbiased speculative rejection sampling for [rows, columns] logits.
// Eliminates D2H full-vocab logits transfer and CPU sorting; also optionally advances
// device-side suffix_step and batched 3D M-RoPE positions[3 * rows] in the same launch.
template <typename T>
__global__ __launch_bounds__(256) void MaskedTopPSampleImpl(
    const T *const __restrict__ logits, const int32_t rows, const int32_t columns,
    const int32_t masked_eos_id, const int32_t mask_start_0, const int32_t mask_end_0,
    const int32_t mask_start_1, const int32_t mask_end_1, const float *const sampling_params,
    const uint64_t *const seed_ptr, const int32_t *const suffix_step, int32_t *const positions,
    const int32_t top_k, const float presence_penalty,
    const uint8_t *const __restrict__ present_tokens,
    const int32_t *const __restrict__ draft_tokens, int32_t *const __restrict__ output) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float temperature = sampling_params[0];
  const float top_p = sampling_params[1];
  const int32_t step_val = suffix_step != nullptr ? *suffix_step : 0;
  const bool apply_penalty =
      presence_penalty > 0.0F && (present_tokens != nullptr || draft_tokens != nullptr);
  const int32_t row_draft = draft_tokens != nullptr ? draft_tokens[row] : -1;

  // Cache prior draft tokens [0..row-1] for exact sequential presence_penalty semantics
  // during M=2..8 speculative verification.
  __shared__ int32_t s_prior_drafts[16];
  const int32_t prior_count = (draft_tokens != nullptr && row > 0) ? min(row, 16) : 0;
  if (tid < prior_count) {
    s_prior_drafts[tid] = draft_tokens[tid];
  }
  __syncthreads();

  const T *const row_logits = logits + static_cast<int64_t>(row) * columns;

  // Pass 1: find local & block-wide masked maximum (greedy argmax).
  float local_max = -FLT_MAX;
  int32_t local_id = 0;
  for (int32_t col = tid; col < columns; col += 256) {
    if (IsMaskedId(col, masked_eos_id, mask_start_0, mask_end_0, mask_start_1, mask_end_1)) {
      continue;
    }
    float v = ToFloat(row_logits[col]);
    if (apply_penalty && IsTokenPresent(col, present_tokens, s_prior_drafts, prior_count)) {
      v -= presence_penalty;
    }
    if (v > local_max) {
      local_max = v;
      local_id = col;
    }
  }

  __shared__ float smem_val[256];
  __shared__ int32_t smem_id[256];
  smem_val[tid] = local_max;
  smem_id[tid] = local_id;
  __syncthreads();
  for (int32_t stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (smem_val[tid + stride] > smem_val[tid] ||
          (smem_val[tid + stride] == smem_val[tid] && smem_id[tid + stride] < smem_id[tid])) {
        smem_val[tid] = smem_val[tid + stride];
        smem_id[tid] = smem_id[tid + stride];
      }
    }
    __syncthreads();
  }
  const float global_max = smem_val[0];
  const int32_t greedy_id = smem_id[0];

  int32_t chosen_id = greedy_id;
  if (temperature > 0.0F && isfinite(global_max)) {
    // Pass 2: compute exact masked partition sum_exp and keep each thread's top-2 candidates
    // (512-item pool), then extract up to k_limit candidates via 256-thread parallel argmax.
    const float inv_temp = 1.0F / temperature;
    float local_sum = 0.0F;
    float best_v[2] = {-FLT_MAX, -FLT_MAX};
    int32_t best_i[2] = {-1, -1};
    for (int32_t col = tid; col < columns; col += 256) {
      if (IsMaskedId(col, masked_eos_id, mask_start_0, mask_end_0, mask_start_1, mask_end_1)) {
        continue;
      }
      float v = ToFloat(row_logits[col]);
      if (apply_penalty && IsTokenPresent(col, present_tokens, s_prior_drafts, prior_count)) {
        v -= presence_penalty;
      }
      const float scaled = (v - global_max) * inv_temp;
      if (scaled > -30.0F) {
        local_sum += __expf(scaled);
      }
      if (v > best_v[0]) {
        best_v[1] = best_v[0];
        best_i[1] = best_i[0];
        best_v[0] = v;
        best_i[0] = col;
      } else if (v > best_v[1]) {
        best_v[1] = v;
        best_i[1] = col;
      }
    }

    smem_val[tid] = local_sum;
    __syncthreads();
    for (int32_t stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        smem_val[tid] += smem_val[tid + stride];
      }
      __syncthreads();
    }
    const float total_sum = fmaxf(smem_val[0], 1.0e-12F);

    __shared__ float pool_val[512];
    __shared__ int32_t pool_id[512];
    pool_val[tid * 2] = best_v[0];
    pool_id[tid * 2] = best_i[0];
    pool_val[tid * 2 + 1] = best_v[1];
    pool_id[tid * 2 + 1] = best_i[1];
    __syncthreads();

    __shared__ float top_probs[kNucleusCap];
    __shared__ int32_t top_ids[kNucleusCap];
    __shared__ int32_t s_count;
    __shared__ float s_cum_prob;
    __shared__ int32_t s_done;
    if (tid == 0) {
      s_count = 0;
      s_cum_prob = 0.0F;
      s_done = 0;
    }
    __syncthreads();

    const int32_t k_limit = (top_k > 0 && top_k < kNucleusCap) ? top_k : kNucleusCap;
    const float target_p = fminf(fmaxf(top_p, 0.01F), 1.0F);
    const bool apply_top_p = (top_p > 0.0F && top_p < 1.0F);

    // Parallel block-wide top-k extraction (each iteration scans 512 items in 256 threads).
    for (int32_t k = 0; k < k_limit; ++k) {
      if (s_done != 0) {
        break;
      }
      const int32_t p0 = tid * 2;
      const int32_t p1 = p0 + 1;
      float v = pool_val[p0];
      int32_t pos = p0;
      if (pool_val[p1] > v || (pool_val[p1] == v && pool_id[p1] < pool_id[p0])) {
        v = pool_val[p1];
        pos = p1;
      }
      smem_val[tid] = v;
      smem_id[tid] = pos;
      __syncthreads();
      for (int32_t stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
          const float rv = smem_val[tid + stride];
          const float lv = smem_val[tid];
          if (rv > lv || (rv == lv && pool_id[smem_id[tid + stride]] < pool_id[smem_id[tid]])) {
            smem_val[tid] = rv;
            smem_id[tid] = smem_id[tid + stride];
          }
        }
        __syncthreads();
      }
      if (tid == 0) {
        const int32_t max_pos = smem_id[0];
        const float max_v = smem_val[0];
        if (max_pos < 0 || pool_id[max_pos] < 0 || !isfinite(max_v)) {
          s_done = 1;
        } else {
          const float prob = __expf((max_v - global_max) * inv_temp) / total_sum;
          top_probs[s_count] = prob;
          top_ids[s_count] = pool_id[max_pos];
          pool_val[max_pos] = -FLT_MAX;
          s_cum_prob += prob;
          ++s_count;
          // When top_k is active, collect up to k_limit first before applying top_p so
          // top_p is evaluated over the top-k normalized distribution; otherwise stop early.
          if (top_k <= 0 && apply_top_p && s_cum_prob >= target_p) {
            s_done = 1;
          }
        }
      }
      __syncthreads();
    }

    if (tid == 0 && s_count > 0 && s_cum_prob > 0.0F) {
      int32_t active_count = s_count;
      float active_sum = s_cum_prob;
      if (top_k > 0 && apply_top_p) {
        const float cutoff = target_p * s_cum_prob;
        float running = 0.0F;
        for (int32_t k = 0; k < s_count; ++k) {
          running += top_probs[k];
          if (running >= cutoff) {
            active_count = k + 1;
            active_sum = running;
            break;
          }
        }
      }

      if (row_draft >= 0) {
        // Exact unbiased speculative rejection sampling for deterministic draft token q = 1_{d}:
        //   1. Accept draft with probability p(d) = top_probs[draft_pos] / active_sum.
        //   2. On reject, draw from residual distribution p'(x) = p(x) * 1_{x != d} / (1 - p(d)).
        int32_t draft_pos = -1;
        for (int32_t k = 0; k < active_count; ++k) {
          if (top_ids[k] == row_draft) {
            draft_pos = k;
            break;
          }
        }
        const float draft_prob = (draft_pos >= 0 && active_sum > 0.0F)
                                     ? (top_probs[draft_pos] / active_sum)
                                     : 0.0F;
        const float u_accept = HashUniform01(*seed_ptr, step_val, row * 2);
        if (draft_pos >= 0 && (u_accept < draft_prob || active_count == 1)) {
          chosen_id = row_draft;
        } else {
          const float residual_sum =
              draft_pos >= 0 ? fmaxf(active_sum - top_probs[draft_pos], 0.0F) : active_sum;
          if (residual_sum <= 1.0e-12F) {
            chosen_id = (draft_pos >= 0) ? row_draft : top_ids[0];
          } else {
            const float u_res = HashUniform01(*seed_ptr, step_val, row * 2 + 1) * residual_sum;
            float running = 0.0F;
            int32_t fallback_id = top_ids[0];
            for (int32_t k = 0; k < active_count; ++k) {
              if (k == draft_pos) {
                continue;
              }
              fallback_id = top_ids[k];
              running += top_probs[k];
              if (u_res <= running) {
                chosen_id = top_ids[k];
                fallback_id = -1;
                break;
              }
            }
            if (fallback_id >= 0) {
              chosen_id = fallback_id;
            }
          }
        }
      } else {
        const float u = HashUniform01(*seed_ptr, step_val, row * 2) * active_sum;
        float running = 0.0F;
        chosen_id = top_ids[active_count - 1];
        for (int32_t k = 0; k < active_count; ++k) {
          running += top_probs[k];
          if (u <= running) {
            chosen_id = top_ids[k];
            break;
          }
        }
      }
    }
  }

  if (tid == 0) {
    output[row] = chosen_id;
    if (positions != nullptr) {
      ++positions[row];
      ++positions[rows + row];
      ++positions[2 * rows + row];
    }
  }
}

// Launched on the same stream strictly after MaskedTopPSampleImpl completes across all rows,
// eliminating cross-block read/write races on *suffix_step when rows > 1.
template <typename T>
__global__ void AdvanceSamplingStepImpl(int32_t *const suffix_step) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && suffix_step != nullptr) {
    ++*suffix_step;
  }
}

} // namespace masked_top_p_sample_kernel
} // namespace kernels
} // namespace omni_runtime

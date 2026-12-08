#pragma once
#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace ple_kernel {

__device__ inline float DecodeFp8E4M3(const uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t packed = 0U;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(packed) : "h"(static_cast<uint16_t>(code)));
  return __half2float(__ushort_as_half(static_cast<uint16_t>(packed)));
#else
  const uint32_t sign = (code >> 7U) & 1U;
  const uint32_t exp = (code >> 3U) & 15U;
  const uint32_t man = code & 7U;
  if (exp == 15U && man == 7U) {
    return 0.0f;
  }
  float val = 0.0f;
  if (exp == 0U) {
    val = static_cast<float>(man) * 0.001953125f;
  } else {
    val = __uint_as_float(((exp + 120U) << 23U) | (man << 20U));
  }
  return sign != 0U ? -val : val;
#endif
}

// Fused N-gram SplitMix hash + cross-EOS boundary handling + FP8 E4M3FN gather & dequant.
// Grid: (token_count * total_heads, 1, 1), Block: (min(head_dim, 256), 1, 1).
template <typename T>
__global__ void PleNgramLookupImpl(
    const int32_t *const __restrict__ token_ids, const int32_t *const __restrict__ history,
    const int64_t *const __restrict__ multipliers, const int64_t *const __restrict__ offsets,
    const int64_t *const __restrict__ vocab_sizes, const uint8_t *const __restrict__ table,
    const float *const __restrict__ weight_scale, const int32_t token_count,
    const int32_t ngram_size, const int32_t heads_per_ngram, const int32_t head_dim,
    const int32_t eos_token_id, const uint64_t vocab_rows, T *const __restrict__ output) {
  const int32_t total_heads = (ngram_size - 1) * heads_per_ngram;
  const int32_t block_id = static_cast<int32_t>(blockIdx.x);
  if (block_id >= token_count * total_heads) {
    return;
  }
  const int32_t token = block_id / total_heads;
  const int32_t head = block_id % total_heads;
  const int32_t ngram_len = (head / heads_per_ngram) + 2;
  const int32_t hist_len = ngram_size - 1;

  // Read token window [pos - ngram_len + 1 .. pos] with EOS segment clamping.
  const auto read_seq = [&](const int32_t seq_pos) -> int64_t {
    if (seq_pos < 0) {
      return static_cast<int64_t>(eos_token_id);
    }
    if (seq_pos < hist_len) {
      return static_cast<int64_t>(history[seq_pos]);
    }
    return static_cast<int64_t>(token_ids[seq_pos - hist_len]);
  };

  const int32_t cur_pos = hist_len + token;
  const int64_t tok0 = read_seq(cur_pos);
  uint64_t mix = static_cast<uint64_t>(tok0) * static_cast<uint64_t>(multipliers[0]);
  bool hit_eos = false;
  for (int32_t shift = 1; shift < ngram_len; ++shift) {
    int64_t prev_tok = static_cast<int64_t>(eos_token_id);
    if (!hit_eos) {
      prev_tok = read_seq(cur_pos - shift);
      if (prev_tok == static_cast<int64_t>(eos_token_id)) {
        hit_eos = true;
      }
    }
    mix ^= static_cast<uint64_t>(prev_tok) * static_cast<uint64_t>(multipliers[shift]);
  }

  const int64_t v_size = vocab_sizes[head];
  int64_t rem = static_cast<int64_t>(mix) % v_size;
  if (rem < 0) {
    rem += v_size;
  }
  const int64_t row_id = rem + offsets[head];
  const float scale = weight_scale[0];
  const uint64_t out_base =
      (static_cast<uint64_t>(token) * total_heads + static_cast<uint64_t>(head)) * head_dim;
  const bool is_valid_row = row_id >= 0 && static_cast<uint64_t>(row_id) < vocab_rows;
  const uint64_t row_base = is_valid_row ? static_cast<uint64_t>(row_id) * head_dim : 0ULL;

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim;
       d += static_cast<int32_t>(blockDim.x)) {
    const float value = is_valid_row ? DecodeFp8E4M3(table[row_base + d]) * scale : 0.0f;
    output[out_base + d] = FromFloat<T>(value);
  }
}

template <typename T>
__global__ void PleNgramUpdateHistoryImpl(const int32_t *const __restrict__ token_ids,
                                          const int32_t token_count, const int32_t hist_len,
                                          int32_t *const __restrict__ history) {
  if (threadIdx.x != 0 || blockIdx.x != 0 || hist_len <= 0 || token_count <= 0) {
    return;
  }
  int32_t next_hist[8];
  const int32_t total = hist_len + token_count;
  for (int32_t i = 0; i < hist_len; ++i) {
    const int32_t src = total - hist_len + i;
    next_hist[i] = src < hist_len ? history[src] : token_ids[src - hist_len];
  }
  for (int32_t i = 0; i < hist_len; ++i) {
    history[i] = next_hist[i];
  }
}

// Fused PLE gate & value broadcast:
// gate = sum_d(key[t,c,d] * query[t,c,d]) / sqrt(H)
// g = sigmoid(copysign(sqrt(max(|gate|, 1e-6)), gate))
// output[t,c,d] = g * value[t,d].
template <typename T>
__global__ void PleGateValueImpl(const T *const __restrict__ key,
                                 const T *const __restrict__ query,
                                 const T *const __restrict__ value, const int32_t token_count,
                                 const int32_t hc_count, const int32_t hidden_size,
                                 T *const __restrict__ output) {
  const int32_t block_row = static_cast<int32_t>(blockIdx.x);
  if (block_row >= token_count * hc_count) {
    return;
  }
  const int32_t token = block_row / hc_count;
  const uint64_t kq_base = static_cast<uint64_t>(block_row) * hidden_size;
  const uint64_t v_base = static_cast<uint64_t>(token) * hidden_size;
  float dot = 0.0f;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size;
       d += static_cast<int32_t>(blockDim.x)) {
    dot = fmaf(ToFloat(key[kq_base + d]), ToFloat(query[kq_base + d]), dot);
  }
  __shared__ float warp_values[32];
  dot = BlockReduceSum(dot, warp_values);
  const float scaled = dot * rsqrtf(static_cast<float>(hidden_size));
  const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(scaled), 1.0e-6f)), scaled);
  const float gate = 1.0f / (1.0f + __expf(-signed_sqrt));
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size;
       d += static_cast<int32_t>(blockDim.x)) {
    output[kq_base + d] = FromFloat<T>(gate * ToFloat(value[v_base + d]));
  }
}

// Dilated causal depthwise Conv1d + SiLU + residual add into hidden_state, updating conv state.
// state layout: [channels, state_len] where state_len = (kernel_size - 1) * dilation.
template <typename T>
__global__ void DilatedCausalConv1dAddImpl(
    const T *const __restrict__ input, const T *const __restrict__ residual,
    const float *const __restrict__ weight, const int32_t token_count, const int32_t channels,
    const int32_t kernel_size, const int32_t dilation, float *const __restrict__ state,
    T *const __restrict__ hidden_state) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const int32_t state_len = (kernel_size - 1) * dilation;
  const uint64_t state_base = static_cast<uint64_t>(c) * state_len;
  const uint64_t weight_base = static_cast<uint64_t>(c) * kernel_size;

  float w_reg[8];
  for (int32_t k = 0; k < kernel_size; ++k) {
    w_reg[k] = weight[weight_base + k];
  }

  for (int32_t t = 0; t < token_count; ++t) {
    float acc = 0.0f;
    for (int32_t k = 0; k < kernel_size; ++k) {
      const int32_t lag = (kernel_size - 1 - k) * dilation;
      const int32_t src_t = t - lag;
      float x_val = 0.0f;
      if (src_t >= 0) {
        x_val = ToFloat(input[static_cast<uint64_t>(src_t) * channels + c]);
      } else {
        const int32_t state_idx = state_len + src_t;
        if (state_idx >= 0 && state_idx < state_len) {
          x_val = state[state_base + state_idx];
        }
      }
      acc = fmaf(x_val, w_reg[k], acc);
    }
    const float conv_silu = acc / (1.0f + __expf(-acc));
    const uint64_t out_idx = static_cast<uint64_t>(t) * channels + c;
    const float updated =
        ToFloat(hidden_state[out_idx]) + ToFloat(residual[out_idx]) + conv_silu;
    hidden_state[out_idx] = FromFloat<T>(updated);
  }

  // Update dilated conv state ring with the last state_len inputs.
  float next_state[16];
  const int32_t total = state_len + token_count;
  for (int32_t i = 0; i < state_len; ++i) {
    const int32_t src = total - state_len + i;
    next_state[i] = src < state_len
                        ? state[state_base + src]
                        : ToFloat(input[static_cast<uint64_t>(src - state_len) * channels + c]);
  }
  for (int32_t i = 0; i < state_len; ++i) {
    state[state_base + i] = next_state[i];
  }
}

} // namespace ple_kernel
} // namespace kernels
} // namespace omni_runtime

inline float DecodeFp8E4M3Cl(uchar code) {
  const uint sign = (code >> 7U) & 1U;
  const uint exp_bits = (code >> 3U) & 15U;
  const uint man = code & 7U;
  if (exp_bits == 15U && man == 7U) {
    return 0.0f;
  }
  float val = 0.0f;
  if (exp_bits == 0U) {
    val = (float)man * 0.001953125f;
  } else {
    val = as_float(((exp_bits + 120U) << 23U) | (man << 20U));
  }
  return sign != 0U ? -val : val;
}

__kernel void PleNgramLookup(__global uchar *token_ids_buffer, ulong token_ids_offset,
                             __global uchar *history_buffer, ulong history_offset,
                             __global uchar *multipliers_buffer, ulong multipliers_offset,
                             __global uchar *offsets_buffer, ulong offsets_offset,
                             __global uchar *vocab_sizes_buffer, ulong vocab_sizes_offset,
                             __global uchar *table_buffer, ulong table_offset,
                             __global uchar *weight_scale_buffer, ulong weight_scale_offset,
                             int token_count, int ngram_size, int heads_per_ngram, int head_dim,
                             int eos_token_id, ulong vocab_rows, __global uchar *output_buffer,
                             ulong output_offset) {
  const int total_heads = (ngram_size - 1) * heads_per_ngram;
  const int block_id = (int)get_group_id(0);
  if (block_id >= token_count * total_heads) {
    return;
  }
  const __global int *token_ids = (const __global int *)(token_ids_buffer + token_ids_offset);
  const __global int *history = (const __global int *)(history_buffer + history_offset);
  const __global long *multipliers = (const __global long *)(multipliers_buffer + multipliers_offset);
  const __global long *offsets = (const __global long *)(offsets_buffer + offsets_offset);
  const __global long *vocab_sizes = (const __global long *)(vocab_sizes_buffer + vocab_sizes_offset);
  const __global uchar *table = (const __global uchar *)(table_buffer + table_offset);
  const __global float *weight_scale =
      (const __global float *)(weight_scale_buffer + weight_scale_offset);

  const int token = block_id / total_heads;
  const int head = block_id % total_heads;
  const int ngram_len = (head / heads_per_ngram) + 2;
  const int hist_len = ngram_size - 1;
  const int cur_pos = hist_len + token;

  long tok0 = (long)(cur_pos < hist_len ? history[cur_pos] : token_ids[cur_pos - hist_len]);
  ulong mix = (ulong)tok0 * (ulong)multipliers[0];
  int hit_eos = 0;
  for (int shift = 1; shift < ngram_len; ++shift) {
    long prev_tok = (long)eos_token_id;
    if (!hit_eos) {
      const int sp = cur_pos - shift;
      if (sp >= 0) {
        prev_tok = (long)(sp < hist_len ? history[sp] : token_ids[sp - hist_len]);
      }
      if (prev_tok == (long)eos_token_id) {
        hit_eos = 1;
      }
    }
    mix ^= (ulong)prev_tok * (ulong)multipliers[shift];
  }
  const long v_size = vocab_sizes[head];
  long rem = (long)mix % v_size;
  if (rem < 0) {
    rem += v_size;
  }
  const long row_id = rem + offsets[head];
  const float scale = weight_scale[0];
  const ulong out_base = ((ulong)token * (ulong)total_heads + (ulong)head) * (ulong)head_dim;
  const int valid_row = row_id >= 0 && (ulong)row_id < vocab_rows;
  const ulong row_base = valid_row ? (ulong)row_id * (ulong)head_dim : 0UL;
  for (int d = (int)get_local_id(0); d < head_dim; d += (int)get_local_size(0)) {
    const float value = valid_row ? DecodeFp8E4M3Cl(table[row_base + (ulong)d]) * scale : 0.0f;
    WriteScalar(out_base + (ulong)d, value, OMNI_SCALAR(output));
  }
}

__kernel void PleNgramUpdateHistory(__global uchar *token_ids_buffer, ulong token_ids_offset,
                                    int token_count, int hist_len, __global uchar *history_buffer,
                                    ulong history_offset) {
  if (get_global_id(0) != 0 || hist_len <= 0 || token_count <= 0) {
    return;
  }
  const __global int *token_ids = (const __global int *)(token_ids_buffer + token_ids_offset);
  __global int *history = (__global int *)(history_buffer + history_offset);
  int next_hist[8];
  const int total = hist_len + token_count;
  for (int i = 0; i < hist_len; ++i) {
    const int src = total - hist_len + i;
    next_hist[i] = src < hist_len ? history[src] : token_ids[src - hist_len];
  }
  for (int i = 0; i < hist_len; ++i) {
    history[i] = next_hist[i];
  }
}

__kernel void PleGateValue(__global uchar *key_buffer, ulong key_offset,
                           __global uchar *query_buffer, ulong query_offset,
                           __global uchar *value_buffer, ulong value_offset, int token_count,
                           int hc_count, int hidden_size, __global uchar *output_buffer,
                           ulong output_offset) {
  const ulong block_row = get_group_id(0);
  if (block_row >= (ulong)token_count * (ulong)hc_count) {
    return;
  }
  const ulong token = block_row / (ulong)hc_count;
  const ulong kq_base = block_row * (ulong)hidden_size;
  const ulong v_base = token * (ulong)hidden_size;
  float dot = 0.0f;
  for (int d = (int)get_local_id(0); d < hidden_size; d += 256) {
    dot = fma(ReadScalar(OMNI_SCALAR(key), kq_base + (ulong)d),
              ReadScalar(OMNI_SCALAR(query), kq_base + (ulong)d), dot);
  }
  __local float scratch[256];
  dot = OmniBlockSum(dot, scratch);
  const float scaled = dot * rsqrt((float)hidden_size);
  const float signed_sqrt = copysign(sqrt(fmax(fabs(scaled), 1.0e-6f)), scaled);
  const float gate = 1.0f / (1.0f + exp(-signed_sqrt));
  for (int d = (int)get_local_id(0); d < hidden_size; d += 256) {
    WriteScalar(kq_base + (ulong)d, gate * ReadScalar(OMNI_SCALAR(value), v_base + (ulong)d),
                OMNI_SCALAR(output));
  }
}

__kernel void DilatedCausalConv1dAdd(__global uchar *input_buffer, ulong input_offset,
                                     __global uchar *residual_buffer, ulong residual_offset,
                                     __global uchar *weight_buffer, ulong weight_offset,
                                     int token_count, int channels, int kernel_size, int dilation,
                                     __global uchar *state_buffer, ulong state_offset,
                                     __global uchar *hidden_state_buffer,
                                     ulong hidden_state_offset) {
  const int c = (int)get_global_id(0);
  if (c >= channels) {
    return;
  }
  const __global float *weight = (const __global float *)(weight_buffer + weight_offset);
  __global float *state = (__global float *)(state_buffer + state_offset);
  const int state_len = (kernel_size - 1) * dilation;
  const ulong state_base = (ulong)c * (ulong)state_len;
  const ulong weight_base = (ulong)c * (ulong)kernel_size;
  float w_reg[8];
  for (int k = 0; k < kernel_size; ++k) {
    w_reg[k] = weight[weight_base + (ulong)k];
  }
  for (int t = 0; t < token_count; ++t) {
    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
      const int lag = (kernel_size - 1 - k) * dilation;
      const int src_t = t - lag;
      float x_val = 0.0f;
      if (src_t >= 0) {
        x_val = ReadScalar(OMNI_SCALAR(input), (ulong)src_t * (ulong)channels + (ulong)c);
      } else {
        const int state_idx = state_len + src_t;
        if (state_idx >= 0 && state_idx < state_len) {
          x_val = state[state_base + (ulong)state_idx];
        }
      }
      acc = fma(x_val, w_reg[k], acc);
    }
    const float conv_silu = acc / (1.0f + exp(-acc));
    const ulong out_idx = (ulong)t * (ulong)channels + (ulong)c;
    const float updated = ReadScalar(OMNI_SCALAR(hidden_state), out_idx) +
                          ReadScalar(OMNI_SCALAR(residual), out_idx) + conv_silu;
    WriteScalar(out_idx, updated, OMNI_SCALAR(hidden_state));
  }
  float next_state[16];
  const int total = state_len + token_count;
  for (int i = 0; i < state_len; ++i) {
    const int src = total - state_len + i;
    next_state[i] =
        src < state_len
            ? state[state_base + (ulong)src]
            : ReadScalar(OMNI_SCALAR(input), (ulong)(src - state_len) * (ulong)channels + (ulong)c);
  }
  for (int i = 0; i < state_len; ++i) {
    state[state_base + (ulong)i] = next_state[i];
  }
}

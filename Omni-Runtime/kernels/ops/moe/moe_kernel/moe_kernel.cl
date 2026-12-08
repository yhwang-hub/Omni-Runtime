inline float Fp8ScaleHalfCl(uint code) {
  const uint exponent = (code >> 3U) & 15U;
  const uint mantissa = code & 7U;
  if (code == 0U || code == 127U) {
    return 0.0f;
  }
  if (exponent == 0U) {
    return (float)mantissa * 0.0009765625f;
  }
  return as_float(((exponent + 119U) << 23U) | (mantissa << 20U));
}

inline int Fp4Value2xCl(uint code) {
  const int mag = (int)((0xC8643210U >> ((code & 7U) * 4U)) & 15U);
  return (code & 8U) != 0U ? -mag : mag;
}

__kernel void MoeTopkRouter(__global uchar *logits_buffer, ulong logits_offset, int token_count,
                            int expert_count, int top_k, int is_renormalize,
                            __global uchar *expert_ids_buffer, ulong expert_ids_offset,
                            __global uchar *expert_weights_buffer, ulong expert_weights_offset) {
  const int token = (int)get_group_id(0);
  if (token >= token_count) {
    return;
  }
  const ulong row_base = (ulong)token * (ulong)expert_count;
  __local float probs[512];
  if (get_local_id(0) == 0) {
    float row_max = -1.0e38f;
    for (int e = 0; e < expert_count; ++e) {
      const float v = ReadScalar(OMNI_SCALAR(logits), row_base + (ulong)e);
      probs[e] = v;
      row_max = fmax(row_max, v);
    }
    float row_sum = 0.0f;
    for (int e = 0; e < expert_count; ++e) {
      const float p = exp(probs[e] - row_max);
      probs[e] = p;
      row_sum += p;
    }
    const float inv_sum = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    for (int e = 0; e < expert_count; ++e) {
      probs[e] *= inv_sum;
    }
    __global int *expert_ids = (__global int *)(expert_ids_buffer + expert_ids_offset);
    __global float *expert_weights = (__global float *)(expert_weights_buffer + expert_weights_offset);
    const ulong out_base = (ulong)token * (ulong)top_k;
    float weight_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      int best_e = 0;
      float best_p = -1.0f;
      for (int e = 0; e < expert_count; ++e) {
        if (probs[e] > best_p) {
          best_p = probs[e];
          best_e = e;
        }
      }
      expert_ids[out_base + (ulong)k] = best_e;
      expert_weights[out_base + (ulong)k] = best_p;
      weight_sum += best_p;
      probs[best_e] = -1.0f;
    }
    if (is_renormalize != 0 && weight_sum > 0.0f) {
      const float inv_w = 1.0f / weight_sum;
      for (int k = 0; k < top_k; ++k) {
        expert_weights[out_base + (ulong)k] *= inv_w;
      }
    }
  }
}

__kernel void MoeNvfp4Ffn(__global uchar *input_buffer, ulong input_offset,
                          __global uchar *expert_ids_buffer, ulong expert_ids_offset,
                          __global uchar *expert_weights_buffer, ulong expert_weights_offset,
                          __global uchar *gate_weight_buffer, ulong gate_weight_offset,
                          __global uchar *gate_scales_buffer, ulong gate_scales_offset,
                          __global uchar *up_weight_buffer, ulong up_weight_offset,
                          __global uchar *up_scales_buffer, ulong up_scales_offset,
                          __global uchar *down_weight_buffer, ulong down_weight_offset,
                          __global uchar *down_scales_buffer, ulong down_scales_offset,
                          __global uchar *intermediate_buffer, ulong intermediate_offset,
                          int token_count, int expert_count, int top_k, int hidden_size,
                          int intermediate_size, __global uchar *output_buffer,
                          ulong output_offset) {
  const int token = (int)get_group_id(0);
  if (token >= token_count) {
    return;
  }
  const int lid = (int)get_local_id(0);
  const int lsz = (int)get_local_size(0);
  const __global int *expert_ids = (const __global int *)(expert_ids_buffer + expert_ids_offset);
  const __global float *expert_weights =
      (const __global float *)(expert_weights_buffer + expert_weights_offset);
  const __global uchar *gate_w = (const __global uchar *)(gate_weight_buffer + gate_weight_offset);
  const __global float *gate_s = (const __global float *)(gate_scales_buffer + gate_scales_offset);
  const __global uchar *up_w = (const __global uchar *)(up_weight_buffer + up_weight_offset);
  const __global float *up_s = (const __global float *)(up_scales_buffer + up_scales_offset);
  const __global uchar *down_w = (const __global uchar *)(down_weight_buffer + down_weight_offset);
  const __global float *down_s = (const __global float *)(down_scales_buffer + down_scales_offset);
  __global float *inter = (__global float *)(intermediate_buffer + intermediate_offset);

  const int h_blocks = hidden_size / 64;
  const ulong h_row_bytes = (ulong)h_blocks * 36UL;
  const int i_blocks = intermediate_size / 64;
  const ulong i_row_bytes = (ulong)i_blocks * 36UL;

  // Phase 1: gate + up + SwiGLU for each active expert.
  for (int k = 0; k < top_k; ++k) {
    const int expert = expert_ids[(ulong)token * (ulong)top_k + (ulong)k];
    const float gs2 = gate_s[expert];
    const float us2 = up_s[expert];
    for (int row = lid; row < intermediate_size; row += lsz) {
      const ulong row_off = ((ulong)expert * (ulong)intermediate_size + (ulong)row) * h_row_bytes;
      float g_acc = 0.0f;
      float u_acc = 0.0f;
      for (int b = 0; b < h_blocks; ++b) {
        const __global uchar *gb = gate_w + row_off + (ulong)b * 36UL;
        const __global uchar *ub = up_w + row_off + (ulong)b * 36UL;
        for (int sub = 0; sub < 4; ++sub) {
          const float gs = Fp8ScaleHalfCl(gb[sub]);
          const float us = Fp8ScaleHalfCl(ub[sub]);
          for (int j = 0; j < 8; ++j) {
            const ulong c0 = (ulong)token * (ulong)hidden_size + (ulong)(b * 64 + sub * 16 + j);
            const float x0 = ReadScalar(OMNI_SCALAR(input), c0);
            const float x1 = ReadScalar(OMNI_SCALAR(input), c0 + 8UL);
            const uint gp = gb[4 + sub * 8 + j];
            const uint up = ub[4 + sub * 8 + j];
            g_acc = fma(x0, (float)Fp4Value2xCl(gp & 15U) * gs, g_acc);
            g_acc = fma(x1, (float)Fp4Value2xCl((gp >> 4U) & 15U) * gs, g_acc);
            u_acc = fma(x0, (float)Fp4Value2xCl(up & 15U) * us, u_acc);
            u_acc = fma(x1, (float)Fp4Value2xCl((up >> 4U) & 15U) * us, u_acc);
          }
        }
      }
      g_acc *= gs2;
      u_acc *= us2;
      const float silu = g_acc / (1.0f + exp(-g_acc));
      inter[((ulong)token * (ulong)top_k + (ulong)k) * (ulong)intermediate_size + (ulong)row] =
          silu * u_acc;
    }
  }
  barrier(CLK_GLOBAL_MEM_FENCE);

  // Phase 2: down projection + weighted accumulation.
  for (int out_row = lid; out_row < hidden_size; out_row += lsz) {
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      const int expert = expert_ids[(ulong)token * (ulong)top_k + (ulong)k];
      const float rw = expert_weights[(ulong)token * (ulong)top_k + (ulong)k] * down_s[expert];
      const ulong row_off = ((ulong)expert * (ulong)hidden_size + (ulong)out_row) * i_row_bytes;
      const __global float *x_ptr =
          inter + ((ulong)token * (ulong)top_k + (ulong)k) * (ulong)intermediate_size;
      float acc = 0.0f;
      for (int b = 0; b < i_blocks; ++b) {
        const __global uchar *db = down_w + row_off + (ulong)b * 36UL;
        for (int sub = 0; sub < 4; ++sub) {
          const float ds = Fp8ScaleHalfCl(db[sub]);
          for (int j = 0; j < 8; ++j) {
            const int idx0 = b * 64 + sub * 16 + j;
            const uint dp = db[4 + sub * 8 + j];
            acc = fma(x_ptr[idx0], (float)Fp4Value2xCl(dp & 15U) * ds, acc);
            acc = fma(x_ptr[idx0 + 8], (float)Fp4Value2xCl((dp >> 4U) & 15U) * ds, acc);
          }
        }
      }
      total = fma(rw, acc, total);
    }
    WriteScalar((ulong)token * (ulong)hidden_size + (ulong)out_row, total, OMNI_SCALAR(output));
  }
}

__kernel void SharedExpertGateAdd(__global uchar *routed_output_buffer, ulong routed_output_offset,
                                  __global uchar *shared_output_buffer, ulong shared_output_offset,
                                  __global uchar *gate_logit_buffer, ulong gate_logit_offset,
                                  int token_count, int hidden_size, __global uchar *output_buffer,
                                  ulong output_offset) {
  const ulong total = (ulong)token_count * (ulong)hidden_size;
  const ulong index = get_global_id(0);
  if (index >= total) {
    return;
  }
  const int token = (int)(index / (ulong)hidden_size);
  const float gate = 1.0f / (1.0f + exp(-ReadScalar(OMNI_SCALAR(gate_logit), (ulong)token)));
  const float val = fma(gate, ReadScalar(OMNI_SCALAR(shared_output), index),
                        ReadScalar(OMNI_SCALAR(routed_output), index));
  WriteScalar(index, val, OMNI_SCALAR(output));
}

inline float DecodeFp8E4M3Cl(const uchar code) {
  const uint magnitude = (uint)(code & 127U);
  if (magnitude == 0U || magnitude == 127U) {
    return 0.0f;
  }
  const uint exponent = magnitude >> 3U;
  const uint mantissa = magnitude & 7U;
  float val;
  if (exponent == 0U) {
    val = (float)mantissa * 0.001953125f;
  } else {
    val = as_float(((exponent + 120U) << 23U) | (mantissa << 20U));
  }
  return (code & 128U) != 0U ? -val : val;
}

__kernel void MoeFp8Ffn(__global uchar *input_buffer, ulong input_offset,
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
                        int intermediate_size, __global uchar *output_buffer, ulong output_offset) {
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

  const int h_blocks = hidden_size >> 7;
  const int i_blocks = intermediate_size >> 7;

  // Cache token input in local memory when it fits (up to 4096 floats = 16 KiB).
  __local float l_input[4096];
  const int use_local_in = hidden_size <= 4096 ? 1 : 0;
  if (use_local_in != 0) {
    for (int d = lid; d < hidden_size; d += lsz) {
      l_input[d] = ReadScalar(OMNI_SCALAR(input), (ulong)token * (ulong)hidden_size + (ulong)d);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Phase 1: Gate + Up + SwiGLU for each routed expert.
  for (int k = 0; k < top_k; ++k) {
    const int expert = expert_ids[(ulong)token * (ulong)top_k + (ulong)k];
    for (int row = lid; row < intermediate_size; row += lsz) {
      const ulong row_off =
          ((ulong)expert * (ulong)intermediate_size + (ulong)row) * (ulong)hidden_size;
      const ulong s_base =
          ((ulong)expert * (ulong)i_blocks + (ulong)(row >> 7)) * (ulong)h_blocks;
      float g_acc = 0.0f;
      float u_acc = 0.0f;
      for (int b = 0; b < h_blocks; ++b) {
        const float gs = gate_s[s_base + (ulong)b];
        const float us = up_s[s_base + (ulong)b];
        const int base_col = b << 7;
        float g_dot = 0.0f;
        float u_dot = 0.0f;
        for (int j = 0; j < 128; j += 4) {
          const int c = base_col + j;
          const uchar4 gv = vload4(0, gate_w + row_off + (ulong)c);
          const uchar4 uv = vload4(0, up_w + row_off + (ulong)c);
          float x0;
          float x1;
          float x2;
          float x3;
          if (use_local_in != 0) {
            x0 = l_input[c];
            x1 = l_input[c + 1];
            x2 = l_input[c + 2];
            x3 = l_input[c + 3];
          } else {
            const ulong in_off = (ulong)token * (ulong)hidden_size + (ulong)c;
            x0 = ReadScalar(OMNI_SCALAR(input), in_off);
            x1 = ReadScalar(OMNI_SCALAR(input), in_off + 1UL);
            x2 = ReadScalar(OMNI_SCALAR(input), in_off + 2UL);
            x3 = ReadScalar(OMNI_SCALAR(input), in_off + 3UL);
          }
          g_dot = fma(x0, DecodeFp8E4M3Cl(gv.s0), g_dot);
          g_dot = fma(x1, DecodeFp8E4M3Cl(gv.s1), g_dot);
          g_dot = fma(x2, DecodeFp8E4M3Cl(gv.s2), g_dot);
          g_dot = fma(x3, DecodeFp8E4M3Cl(gv.s3), g_dot);
          u_dot = fma(x0, DecodeFp8E4M3Cl(uv.s0), u_dot);
          u_dot = fma(x1, DecodeFp8E4M3Cl(uv.s1), u_dot);
          u_dot = fma(x2, DecodeFp8E4M3Cl(uv.s2), u_dot);
          u_dot = fma(x3, DecodeFp8E4M3Cl(uv.s3), u_dot);
        }
        g_acc = fma(g_dot, gs, g_acc);
        u_acc = fma(u_dot, us, u_acc);
      }
      const float silu = g_acc / (1.0f + exp(-g_acc));
      inter[((ulong)token * (ulong)top_k + (ulong)k) * (ulong)intermediate_size + (ulong)row] =
          silu * u_acc;
    }
  }
  barrier(CLK_GLOBAL_MEM_FENCE);

  // Phase 2: Down projection + router-weighted accumulation.
  for (int out_row = lid; out_row < hidden_size; out_row += lsz) {
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      const int expert = expert_ids[(ulong)token * (ulong)top_k + (ulong)k];
      const float rw = expert_weights[(ulong)token * (ulong)top_k + (ulong)k];
      const ulong row_off =
          ((ulong)expert * (ulong)hidden_size + (ulong)out_row) * (ulong)intermediate_size;
      const ulong s_base =
          ((ulong)expert * (ulong)h_blocks + (ulong)(out_row >> 7)) * (ulong)i_blocks;
      const __global float *x_ptr =
          inter + ((ulong)token * (ulong)top_k + (ulong)k) * (ulong)intermediate_size;
      float acc = 0.0f;
      for (int b = 0; b < i_blocks; ++b) {
        const float ds = down_s[s_base + (ulong)b];
        const int base_col = b << 7;
        float dot = 0.0f;
        for (int j = 0; j < 128; j += 4) {
          const int c = base_col + j;
          const uchar4 dv = vload4(0, down_w + row_off + (ulong)c);
          const float4 xv = vload4(0, x_ptr + c);
          dot = fma(xv.s0, DecodeFp8E4M3Cl(dv.s0), dot);
          dot = fma(xv.s1, DecodeFp8E4M3Cl(dv.s1), dot);
          dot = fma(xv.s2, DecodeFp8E4M3Cl(dv.s2), dot);
          dot = fma(xv.s3, DecodeFp8E4M3Cl(dv.s3), dot);
        }
        acc = fma(dot, ds, acc);
      }
      total = fma(rw, acc, total);
    }
    WriteScalar((ulong)token * (ulong)hidden_size + (ulong)out_row, total, OMNI_SCALAR(output));
  }
}

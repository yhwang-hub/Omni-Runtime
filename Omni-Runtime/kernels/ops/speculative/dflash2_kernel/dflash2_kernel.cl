__kernel void DFlashGroupedConv(__global uchar *input_buffer, ulong input_offset,
                                __global uchar *coeff_buffer, ulong coeff_offset,
                                __global uchar *base_kernel_buffer, ulong base_kernel_offset,
                                int block_size, int hidden_size, int group_size, int taps,
                                int side, __global uchar *output_buffer, ulong output_offset) {
  const ulong total = (ulong)block_size * (ulong)hidden_size;
  const ulong idx = get_global_id(0);
  if (idx >= total) {
    return;
  }
  const int t = (int)(idx / (ulong)hidden_size);
  const int d = (int)(idx % (ulong)hidden_size);
  const int num_groups = hidden_size / group_size;
  const int g = d / group_size;
  const __global float *base_kernel =
      (const __global float *)(base_kernel_buffer + base_kernel_offset);

  float acc = 0.0f;
  for (int tap = 0; tap < taps; ++tap) {
    if (t < tap) {
      break;
    }
    const int base_idx = (side * taps + tap) * hidden_size + d;
    const int coeff_idx = ((t * 2 + side) * taps + tap) * num_groups + g;
    const float w = base_kernel[base_idx] + ReadScalar(OMNI_SCALAR(coeff), (ulong)coeff_idx);
    const float x = ReadScalar(OMNI_SCALAR(input), (ulong)(t - tap) * (ulong)hidden_size + (ulong)d);
    acc = fma(w, x, acc);
  }
  WriteScalar(idx, acc, OMNI_SCALAR(output));
}

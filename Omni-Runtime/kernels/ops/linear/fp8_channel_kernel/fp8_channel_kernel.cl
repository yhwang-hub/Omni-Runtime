inline float DecodeFp8E4M3ChannelCl(const uchar code) {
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

__kernel void Fp8ChannelLinear(__global uchar *input_buffer, ulong input_offset,
                               __global uchar *weight_buffer, ulong weight_offset,
                               __global uchar *weight_scales_buffer, ulong weight_scales_offset,
                               int rows, int inner, int columns, __global uchar *output_buffer,
                               ulong output_offset) {
  const ulong index = get_global_id(0);
  const ulong total = (ulong)rows * (ulong)columns;
  if (index >= total) {
    return;
  }
  const int row = (int)(index / (ulong)columns);
  const int column = (int)(index % (ulong)columns);
  const __global uchar *weight = (const __global uchar *)(weight_buffer + weight_offset);
  const __global float *scales =
      (const __global float *)(weight_scales_buffer + weight_scales_offset);
  const ulong x_base = (ulong)row * (ulong)inner;
  const ulong w_base = (ulong)column * (ulong)inner;

  float acc = 0.0f;
  int k = 0;
  for (; k + 3 < inner; k += 4) {
    const uchar4 wv = vload4(0, weight + w_base + (ulong)k);
    acc = fma(ReadScalar(OMNI_SCALAR(input), x_base + (ulong)k), DecodeFp8E4M3ChannelCl(wv.s0),
              acc);
    acc = fma(ReadScalar(OMNI_SCALAR(input), x_base + (ulong)(k + 1)),
              DecodeFp8E4M3ChannelCl(wv.s1), acc);
    acc = fma(ReadScalar(OMNI_SCALAR(input), x_base + (ulong)(k + 2)),
              DecodeFp8E4M3ChannelCl(wv.s2), acc);
    acc = fma(ReadScalar(OMNI_SCALAR(input), x_base + (ulong)(k + 3)),
              DecodeFp8E4M3ChannelCl(wv.s3), acc);
  }
  for (; k < inner; ++k) {
    acc = fma(ReadScalar(OMNI_SCALAR(input), x_base + (ulong)k),
              DecodeFp8E4M3ChannelCl(weight[w_base + (ulong)k]), acc);
  }
  WriteScalar(index, acc * scales[column], OMNI_SCALAR(output));
}

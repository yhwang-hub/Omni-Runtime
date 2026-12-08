__kernel void HyperConnectionExpand(__global uchar *input_buffer, ulong input_offset,
                                    int token_count, int hc_count, int hidden_size,
                                    __global uchar *output_buffer, ulong output_offset) {
  const ulong total = (ulong)token_count * (ulong)hc_count * (ulong)hidden_size;
  const ulong index = get_global_id(0);
  if (index >= total) {
    return;
  }
  const int d = (int)(index % (ulong)hidden_size);
  const int token = (int)(index / ((ulong)hc_count * (ulong)hidden_size));
  const float val = ReadScalar(OMNI_SCALAR(input), (ulong)token * (ulong)hidden_size + (ulong)d);
  WriteScalar(index, val, OMNI_SCALAR(output));
}

__kernel void GroupedRmsNorm(__global uchar *input_buffer, ulong input_offset,
                             __global uchar *weight_buffer, ulong weight_offset, int rows,
                             int groups, int group_size, float epsilon,
                             __global uchar *output_buffer, ulong output_offset) {
  const ulong block_row = get_group_id(0);
  if (block_row >= (ulong)rows * (ulong)groups) {
    return;
  }
  const int group = (int)(block_row % (ulong)groups);
  const ulong base = block_row * (ulong)group_size;
  const ulong weight_base = (ulong)group * (ulong)group_size;
  const __global float *weight_f32 = (const __global float *)(weight_buffer + weight_offset);
  float sum = 0.0f;
  for (int d = get_local_id(0); d < group_size; d += 256) {
    const float value = ReadScalar(OMNI_SCALAR(input), base + (ulong)d);
    sum = fma(value, value, sum);
  }
  __local float scratch[256];
  sum = OmniBlockSum(sum, scratch);
  const float inverse = rsqrt(sum / (float)group_size + epsilon);
  for (int d = get_local_id(0); d < group_size; d += 256) {
    const float normalized =
        ReadScalar(OMNI_SCALAR(input), base + (ulong)d) * inverse * weight_f32[weight_base + d];
    WriteScalar(base + (ulong)d, normalized, OMNI_SCALAR(output));
  }
}

__kernel void HyperConnectionSiluScale(__global uchar *input_buffer, ulong input_offset,
                                       ulong element_count, float scale,
                                       __global uchar *output_buffer, ulong output_offset) {
  const ulong index = get_global_id(0);
  if (index >= element_count) {
    return;
  }
  const float scaled = ReadScalar(OMNI_SCALAR(input), index) * scale;
  const float activated = scaled / (1.0f + exp(-scaled));
  WriteScalar(index, activated, OMNI_SCALAR(output));
}

__kernel void HyperConnectionMixReduce(__global uchar *normed_buffer, ulong normed_offset,
                                       __global uchar *weights_buffer, ulong weights_offset,
                                       int token_count, int hc_count, int hidden_size,
                                       __global uchar *output_buffer, ulong output_offset) {
  const ulong total = (ulong)token_count * (ulong)hidden_size;
  const ulong index = get_global_id(0);
  if (index >= total) {
    return;
  }
  const int token = (int)(index / (ulong)hidden_size);
  const int d = (int)(index % (ulong)hidden_size);
  const ulong row_base = (ulong)token * (ulong)hc_count * (ulong)hidden_size + (ulong)d;
  float sum = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    const ulong offset = row_base + (ulong)c * (ulong)hidden_size;
    const float gate = 1.0f / (1.0f + exp(-ReadScalar(OMNI_SCALAR(weights), offset)));
    sum = fma(gate, ReadScalar(OMNI_SCALAR(normed), offset), sum);
  }
  WriteScalar(index, sum / (float)hc_count, OMNI_SCALAR(output));
}

__kernel void HyperConnectionCombine(__global uchar *residual_buffer, ulong residual_offset,
                                     __global uchar *block_output_buffer, ulong block_output_offset,
                                     __global uchar *inject_buffer, ulong inject_offset,
                                     int token_count, int hc_count, int hidden_size,
                                     __global uchar *output_buffer, ulong output_offset) {
  const ulong total = (ulong)token_count * (ulong)hc_count * (ulong)hidden_size;
  const ulong index = get_global_id(0);
  if (index >= total) {
    return;
  }
  const int d = (int)(index % (ulong)hidden_size);
  const ulong stream_row = index / (ulong)hidden_size;
  const int token = (int)(stream_row / (ulong)hc_count);
  const float scaled = ReadScalar(OMNI_SCALAR(inject), stream_row) / (float)hc_count;
  const float weight = 2.0f / (1.0f + exp(-scaled));
  const float block_val =
      ReadScalar(OMNI_SCALAR(block_output), (ulong)token * (ulong)hidden_size + (ulong)d);
  WriteScalar(index, fma(block_val, weight, ReadScalar(OMNI_SCALAR(residual), index)),
              OMNI_SCALAR(output));
}

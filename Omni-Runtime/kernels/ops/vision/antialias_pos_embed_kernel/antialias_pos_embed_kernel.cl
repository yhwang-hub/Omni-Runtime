inline void OmniComputeAntialiasWeights(const int out_index, const int in_size, const int out_size,
                                        __local int *begin_out, __local int *count_out,
                                        __local float *weights) {
  const float scale = (float)in_size / (float)out_size;
  const float inv_scale = scale >= 1.0f ? (1.0f / scale) : 1.0f;
  const float support = scale >= 1.0f ? scale : 1.0f;
  const float center = scale * ((float)out_index + 0.5f);
  const int begin = max((int)floor(center - support + 0.5f), 0);
  const int end = min((int)floor(center + support + 0.5f), in_size);
  const int count = min(max(end - begin, 0), 32);
  float sum = 0.0f;
  for (int k = 0; k < count; ++k) {
    const float dist = fabs(((float)(begin + k) - center + 0.5f) * inv_scale);
    const float w = fmax(0.0f, 1.0f - dist);
    weights[k] = w;
    sum += w;
  }
  const float inv_sum = sum > 0.0f ? (1.0f / sum) : 0.0f;
  for (int k = 0; k < count; ++k) {
    weights[k] *= inv_sum;
  }
  *begin_out = begin;
  *count_out = count;
}

__kernel void AntialiasPositionEmbedding(__global uchar *input_buffer, ulong input_offset,
                                         __global uchar *position_weight_buffer,
                                         ulong position_weight_offset, int grid_height,
                                         int grid_width, int position_grid_size, int hidden_size,
                                         int merge_size, __global uchar *output_buffer,
                                         ulong output_offset) {
  const int out_patch = (int)get_group_id(0);
  if (out_patch >= grid_height * grid_width) {
    return;
  }

  __local int y_begin;
  __local int y_count;
  __local int x_begin;
  __local int x_count;
  __local float y_weights[32];
  __local float x_weights[32];

  if (get_local_id(0) == 0) {
    const int local_area = merge_size * merge_size;
    const int group = out_patch / local_area;
    const int local_idx = out_patch - group * local_area;
    const int merged_width = grid_width / merge_size;
    const int patch_row = (group / merged_width) * merge_size + (local_idx / merge_size);
    const int patch_col = (group % merged_width) * merge_size + (local_idx % merge_size);
    OmniComputeAntialiasWeights(patch_row, position_grid_size, grid_height, &y_begin, &y_count,
                                y_weights);
    OmniComputeAntialiasWeights(patch_col, position_grid_size, grid_width, &x_begin, &x_count,
                                x_weights);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const ulong patch_offset = (ulong)out_patch * (ulong)hidden_size;
  for (int d = (int)get_local_id(0); d < hidden_size; d += (int)get_local_size(0)) {
    float pos_value = 0.0f;
    for (int ky = 0; ky < y_count; ++ky) {
      const float wy = y_weights[ky];
      const ulong row_base = (ulong)(y_begin + ky) * (ulong)position_grid_size;
      for (int kx = 0; kx < x_count; ++kx) {
        const ulong src_index = (row_base + (ulong)(x_begin + kx)) * (ulong)hidden_size + (ulong)d;
        pos_value =
            fma(wy * x_weights[kx], ReadScalar(OMNI_SCALAR(position_weight), src_index), pos_value);
      }
    }
    const float rounded_pos = RoundScalar(pos_value);
    WriteScalar(patch_offset + (ulong)d,
                ReadScalar(OMNI_SCALAR(input), patch_offset + (ulong)d) + rounded_pos,
                OMNI_SCALAR(output));
  }
}

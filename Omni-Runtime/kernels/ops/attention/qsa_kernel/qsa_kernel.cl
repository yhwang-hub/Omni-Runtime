inline int InterleavedAxisCl(int pair, int height_section, int width_section) {
  const int mod = pair % 3;
  if (mod == 1 && pair < height_section * 3) {
    return 1;
  }
  if (mod == 2 && pair < width_section * 3) {
    return 2;
  }
  return 0;
}

__kernel void QsaIndexCompress(__global uchar *index_qk_buffer, ulong index_qk_offset,
                               __global uchar *position_ids_buffer, ulong position_ids_offset,
                               __global uchar *q_norm_weight_buffer, ulong q_norm_weight_offset,
                               __global uchar *k_norm_weight_buffer, ulong k_norm_weight_offset,
                               __global uchar *pending_keys_buffer, ulong pending_keys_offset,
                               __global uchar *pending_positions_buffer,
                               ulong pending_positions_offset,
                               __global uchar *compressed_k_cache_buffer,
                               ulong compressed_k_cache_offset,
                               __global uchar *cache_position_buffer, ulong cache_position_offset,
                               int has_cache_position, int token_count, int start_position,
                               int index_n_heads, int index_head_dim, int compress_ratio,
                               int rotary_dim, int temporal_section, int height_section,
                               int width_section, float frequency_base, float epsilon,
                               int cache_capacity, __global uchar *index_q_output_buffer,
                               ulong index_q_output_offset) {
  const int tid = (int)get_local_id(0);
  const int block = (int)get_group_id(0);
  const __global int *position_ids =
      (const __global int *)(position_ids_buffer + position_ids_offset);
  const __global float *q_norm_w =
      (const __global float *)(q_norm_weight_buffer + q_norm_weight_offset);
  const __global float *k_norm_w =
      (const __global float *)(k_norm_weight_buffer + k_norm_weight_offset);
  __global float *pending_keys = (__global float *)(pending_keys_buffer + pending_keys_offset);
  __global int *pending_pos = (__global int *)(pending_positions_buffer + pending_positions_offset);
  __global float *comp_k = (__global float *)(compressed_k_cache_buffer + compressed_k_cache_offset);
  __global float *index_q_out = (__global float *)(index_q_output_buffer + index_q_output_offset);
  const int base_pos =
      has_cache_position != 0
          ? ((const __global int *)(cache_position_buffer + cache_position_offset))[0]
          : start_position;
  const int qk_stride = (index_n_heads + 1) * index_head_dim;
  const int half_rot = rotary_dim / 2;
  __local float scratch[256];

  if (block < token_count * index_n_heads) {
    const int token = block / index_n_heads;
    const int head = block % index_n_heads;
    const ulong src_base = (ulong)token * (ulong)qk_stride + (ulong)head * (ulong)index_head_dim;
    const ulong dst_base = (ulong)block * (ulong)index_head_dim;
    float sq = 0.0f;
    for (int d = tid; d < index_head_dim; d += (int)get_local_size(0)) {
      const float v = ReadScalar(OMNI_SCALAR(index_qk), src_base + (ulong)d);
      sq = fma(v, v, sq);
    }
    sq = OmniBlockSum(sq, scratch);
    const float inv_rms = rsqrt(sq / (float)index_head_dim + epsilon);
    for (int d = tid; d < index_head_dim; d += (int)get_local_size(0)) {
      index_q_out[dst_base + (ulong)d] =
          ReadScalar(OMNI_SCALAR(index_qk), src_base + (ulong)d) * inv_rms * q_norm_w[d];
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int pair = tid; pair < half_rot; pair += (int)get_local_size(0)) {
      const int axis = InterleavedAxisCl(pair, height_section, width_section);
      const float pos = (float)position_ids[axis * token_count + token];
      const float angle = pos * pow(frequency_base, -2.0f * (float)pair / (float)rotary_dim);
      const float c = cos(angle);
      const float s = sin(angle);
      const float x0 = index_q_out[dst_base + (ulong)pair];
      const float x1 = index_q_out[dst_base + (ulong)(pair + half_rot)];
      index_q_out[dst_base + (ulong)pair] = x0 * c - x1 * s;
      index_q_out[dst_base + (ulong)(pair + half_rot)] = x1 * c + x0 * s;
    }
    return;
  }

  if (block != token_count * index_n_heads) {
    return;
  }
  const int max_blocks = cache_capacity / compress_ratio;
  __local float pooled[256];
  for (int t = 0; t < token_count; ++t) {
    const int logical_pos = base_pos + t;
    const int slot = logical_pos % compress_ratio;
    const ulong k_src =
        (ulong)t * (ulong)qk_stride + (ulong)index_n_heads * (ulong)index_head_dim;
    for (int d = tid; d < index_head_dim; d += (int)get_local_size(0)) {
      pending_keys[(ulong)slot * (ulong)index_head_dim + (ulong)d] =
          ReadScalar(OMNI_SCALAR(index_qk), k_src + (ulong)d);
    }
    if (tid < 3) {
      pending_pos[slot * 3 + tid] = position_ids[tid * token_count + t];
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (slot == compress_ratio - 1) {
      const int comp_block = logical_pos / compress_ratio;
      if (comp_block >= 0 && comp_block < max_blocks) {
        float sq = 0.0f;
        const float inv_ratio = 1.0f / (float)compress_ratio;
        for (int d = tid; d < index_head_dim; d += (int)get_local_size(0)) {
          float avg = 0.0f;
          for (int r = 0; r < compress_ratio; ++r) {
            avg += pending_keys[(ulong)r * (ulong)index_head_dim + (ulong)d];
          }
          avg *= inv_ratio;
          pooled[d] = avg;
          sq = fma(avg, avg, sq);
        }
        sq = OmniBlockSum(sq, scratch);
        const float inv_rms = rsqrt(sq / (float)index_head_dim + epsilon);
        const ulong dst = (ulong)comp_block * (ulong)index_head_dim;
        for (int d = tid; d < index_head_dim; d += (int)get_local_size(0)) {
          pooled[d] = pooled[d] * inv_rms * k_norm_w[d];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int d = tid; d < index_head_dim; d += (int)get_local_size(0)) {
          comp_k[dst + (ulong)d] = pooled[d];
        }
        for (int pair = tid; pair < half_rot; pair += (int)get_local_size(0)) {
          const int axis = InterleavedAxisCl(pair, height_section, width_section);
          const float pos = (float)pending_pos[axis];
          const float angle = pos * pow(frequency_base, -2.0f * (float)pair / (float)rotary_dim);
          const float c = cos(angle);
          const float s = sin(angle);
          const float x0 = pooled[pair];
          const float x1 = pooled[pair + half_rot];
          comp_k[dst + (ulong)pair] = x0 * c - x1 * s;
          comp_k[dst + (ulong)(pair + half_rot)] = x1 * c + x0 * s;
        }
      }
      barrier(CLK_GLOBAL_MEM_FENCE);
    }
  }
}

__kernel void QsaSparseAttention(__global uchar *query_buffer, ulong query_offset,
                                 __global uchar *key_cache_buffer, ulong key_cache_offset,
                                 __global uchar *value_cache_buffer, ulong value_cache_offset,
                                 __global uchar *cache_position_buffer, ulong cache_position_offset,
                                 int has_cache_position, int query_token_count,
                                 int query_head_count, int key_value_head_count,
                                 int cached_token_count, int start_position, int head_dim,
                                 int indexer_budget, __global uchar *output_buffer,
                                 ulong output_offset) {
  const int q_idx = (int)get_group_id(0) / query_head_count;
  const int q_head = (int)get_group_id(0) % query_head_count;
  if (q_idx >= query_token_count || q_head >= query_head_count) {
    return;
  }
  const int tid = (int)get_local_id(0);
  const int base_pos =
      has_cache_position != 0
          ? ((const __global int *)(cache_position_buffer + cache_position_offset))[0]
          : start_position;
  const int key_limit = min(cached_token_count, base_pos + q_idx + 1);
  const int kv_head = q_head / (query_head_count / key_value_head_count);
  const int kv_stride = key_value_head_count * head_dim;
  const ulong q_base = ((ulong)q_idx * (ulong)query_head_count + (ulong)q_head) * (ulong)head_dim;
  const float scale = rsqrt((float)head_dim);

  __local float q_smem[256];
  __local float scratch[256];
  if (tid < head_dim) {
    q_smem[tid] = ReadScalar(OMNI_SCALAR(query), q_base + (ulong)tid) * scale;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float out_acc = 0.0f;
  float max_score = -1.0e38f;
  float sum_exp = 0.0f;
  const int k_start = key_limit > indexer_budget ? (key_limit - indexer_budget) : 0;
  for (int k_pos = k_start; k_pos < key_limit; ++k_pos) {
    const ulong kv_base = (ulong)k_pos * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim;
    float dot = 0.0f;
    if (tid < head_dim) {
      dot = q_smem[tid] * ReadScalar(OMNI_SCALAR(key_cache), kv_base + (ulong)tid);
    }
    const float score = OmniBlockSum(dot, scratch);
    const float next_max = fmax(max_score, score);
    const float alpha = exp(max_score - next_max);
    const float prob = exp(score - next_max);
    if (tid < head_dim) {
      out_acc = fma(prob, ReadScalar(OMNI_SCALAR(value_cache), kv_base + (ulong)tid),
                    out_acc * alpha);
    }
    sum_exp = sum_exp * alpha + prob;
    max_score = next_max;
  }
  if (tid < head_dim) {
    WriteScalar(q_base + (ulong)tid, sum_exp > 0.0f ? (out_acc / sum_exp) : 0.0f,
                OMNI_SCALAR(output));
  }
}

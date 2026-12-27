#include "common/opencl/kernel_type_utils.cl"

__kernel void BatchedPrefixAttention(
    __global const OMNI_SCALAR *query, __global const OMNI_SCALAR *key,
    __global const OMNI_SCALAR *value, __global const OMNI_SCALAR *prefix_key_cache,
    __global const OMNI_SCALAR *prefix_value_cache, __global OMNI_SCALAR *suffix_key_cache,
    __global OMNI_SCALAR *suffix_value_cache, __global const int *prefix_length_ptr,
    __global const int *suffix_step, const int batch_count, const int max_prefix_tokens,
    const int max_suffix_tokens, const int query_heads, const int kv_heads, const int head_dim,
    __global OMNI_SCALAR *output) {
  const int gid = get_group_id(0);
  const int lid = get_local_id(0);
  const int batch = gid / query_heads;
  const int q_head = gid % query_heads;
  if (batch >= batch_count || q_head >= query_heads) {
    return;
  }
  const int step = suffix_step[0];
  const int prefix_len = min(max(prefix_length_ptr[0], 0), max_prefix_tokens);
  const int kv_head = q_head / (query_heads / kv_heads);
  const int kv_size = kv_heads * head_dim;
  if (q_head == kv_head * (query_heads / kv_heads) && step >= 0 && step < max_suffix_tokens) {
    const long src_base = (long)batch * kv_size + (long)kv_head * head_dim;
    const long dst_base =
        ((long)batch * max_suffix_tokens + step) * kv_size + (long)kv_head * head_dim;
    for (int d = lid; d < head_dim; d += get_local_size(0)) {
      suffix_key_cache[dst_base + d] = key[src_base + d];
      suffix_value_cache[dst_base + d] = value[src_base + d];
    }
  }
  barrier(CLK_GLOBAL_MEM_FENCE);

  if (lid >= head_dim) {
    return;
  }
  const long q_base = ((long)batch * query_heads + q_head) * head_dim;
  const float scale = rsqrt((float)head_dim);
  const int suffix_len = min(max(step + 1, 0), max_suffix_tokens);
  const int total_keys = prefix_len + suffix_len;
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  float acc = 0.0f;
  for (int kpos = 0; kpos < total_keys; ++kpos) {
    __global const OMNI_SCALAR *k_ptr =
        kpos < prefix_len
            ? prefix_key_cache + (long)kpos * kv_size + (long)kv_head * head_dim
            : suffix_key_cache +
                  ((long)batch * max_suffix_tokens + (kpos - prefix_len)) * kv_size +
                  (long)kv_head * head_dim;
    __global const OMNI_SCALAR *v_ptr =
        kpos < prefix_len
            ? prefix_value_cache + (long)kpos * kv_size + (long)kv_head * head_dim
            : suffix_value_cache +
                  ((long)batch * max_suffix_tokens + (kpos - prefix_len)) * kv_size +
                  (long)kv_head * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot += ToFloat(query[q_base + d]) * ToFloat(k_ptr[d]);
    }
    dot *= scale;
    const float new_m = fmax(m_val, dot);
    const float exp_old = m_val == -FLT_MAX ? 0.0f : exp(m_val - new_m);
    const float exp_cur = exp(dot - new_m);
    l_val = l_val * exp_old + exp_cur;
    acc = acc * exp_old + exp_cur * ToFloat(v_ptr[lid]);
    m_val = new_m;
  }
  output[q_base + lid] = FromFloat(l_val > 0.0f ? acc / l_val : 0.0f);
}

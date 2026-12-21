#include "common/opencl/kernel_type_utils.cl"

inline bool IsMaskedId(const int token_id, const int masked_eos_id, const int mask_start_0,
                       const int mask_end_0, const int mask_start_1, const int mask_end_1) {
  return (masked_eos_id >= 0 && token_id == masked_eos_id) ||
         (token_id >= mask_start_0 && token_id < mask_end_0) ||
         (token_id >= mask_start_1 && token_id < mask_end_1);
}

__kernel void MaskedTopPSample(__global const OMNI_SCALAR *logits, const int rows,
                               const int columns, const int masked_eos_id, const int mask_start_0,
                               const int mask_end_0, const int mask_start_1, const int mask_end_1,
                               __global const float *sampling_params,
                               __global const ulong *seed_ptr, __global int *suffix_step,
                               __global int *positions, const int has_step, const int has_pos,
                               const float presence_penalty, __global const uchar *present_tokens,
                               const int has_present, __global int *output) {
  const int row = get_group_id(0);
  if (row >= rows || get_local_id(0) != 0) {
    return;
  }
  const long base = (long)row * columns;
  float best_val = -FLT_MAX;
  int best_id = 0;
  for (int col = 0; col < columns; ++col) {
    if (IsMaskedId(col, masked_eos_id, mask_start_0, mask_end_0, mask_start_1, mask_end_1)) {
      continue;
    }
    float v = ToFloat(logits[base + col]);
    if (has_present && presence_penalty > 0.0f && present_tokens[col] != 0) {
      v -= presence_penalty;
    }
    if (v > best_val) {
      best_val = v;
      best_id = col;
    }
  }
  output[row] = best_id;
  if (has_pos) {
    positions[row] += 1;
    positions[rows + row] += 1;
    positions[2 * rows + row] += 1;
  }
  if (row == 0 && has_step) {
    suffix_step[0] += 1;
  }
}

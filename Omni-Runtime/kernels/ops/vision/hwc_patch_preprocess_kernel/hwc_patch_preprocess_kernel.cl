__kernel void HwcPatchPreprocess(__global uchar *source_buffer, ulong source_offset,
                                 int width_pixels, int height_pixels, int patch_size,
                                 int merge_size, __global uchar *destination_buffer,
                                 ulong destination_offset) {
  const ulong pixel_count = (ulong)width_pixels * (ulong)height_pixels;
  const ulong stride = (ulong)get_global_size(0);
  const int grid_width = width_pixels / patch_size;
  const int merged_width = grid_width / merge_size;
  const int local_area = merge_size * merge_size;
  const int patch_area = patch_size * patch_size;
  const float kInvHalfRange = 1.0f / 127.5f;
  __global const uchar *source = source_buffer + source_offset;

  for (ulong pixel_index = get_global_id(0); pixel_index < pixel_count; pixel_index += stride) {
    const int row = (int)(pixel_index / (ulong)width_pixels);
    const int col = (int)(pixel_index - (ulong)row * (ulong)width_pixels);
    const int patch_row = row / patch_size;
    const int patch_col = col / patch_size;
    const int group_row = patch_row / merge_size;
    const int group_col = patch_col / merge_size;
    const int local_row = patch_row - group_row * merge_size;
    const int local_col = patch_col - group_col * merge_size;
    const int out_patch =
        (group_row * merged_width + group_col) * local_area + local_row * merge_size + local_col;
    const int local_pixel = (row % patch_size) * patch_size + (col % patch_size);
    const ulong dst_base = ((ulong)out_patch * (ulong)patch_area + (ulong)local_pixel) * 3UL;
    for (int channel = 0; channel < 3; ++channel) {
      const float normalized = ((float)source[pixel_index * 3UL + (ulong)channel] - 127.5f) *
                               kInvHalfRange;
      WriteScalar(dst_base + (ulong)channel, normalized, OMNI_SCALAR(destination));
    }
  }
}

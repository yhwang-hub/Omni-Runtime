__kernel void Relu2(__global uchar *input_buffer, ulong input_offset, ulong element_count,
                    __global uchar *output_buffer, ulong output_offset) {
  const ulong stride = (ulong)get_global_size(0);
  for (ulong index = get_global_id(0); index < element_count; index += stride) {
    const float value = fmax(ReadScalar(OMNI_SCALAR(input), index), 0.0f);
    WriteScalar(index, value * value, OMNI_SCALAR(output));
  }
}

__kernel void GeGLU(__global uchar *gate_buffer, ulong gate_offset,
                    __global uchar *up_buffer, ulong up_offset, ulong element_count,
                    __global uchar *output_buffer, ulong output_offset) {
  const ulong stride = (ulong)get_global_size(0);
  const float kSqrt2OverPi = 0.7978845608028654f;
  const float kCubicCoeff = 0.044715f;
  for (ulong index = get_global_id(0); index < element_count; index += stride) {
    const float g = ReadScalar(OMNI_SCALAR(gate), index);
    const float u = ReadScalar(OMNI_SCALAR(up), index);
    const float inner = kSqrt2OverPi * fma(kCubicCoeff, g * g * g, g);
    const float activated = 0.5f * g * (1.0f + tanh(inner));
    WriteScalar(index, activated * u, OMNI_SCALAR(output));
  }
}

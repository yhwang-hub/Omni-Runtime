__kernel void FourierActionEmbed(__global uchar *action_buffer, ulong action_offset, float timestep,
                                 int num_waypoints, int action_dim, int num_fourier_feats,
                                 float max_freq, __global uchar *output_buffer,
                                 ulong output_offset) {
  const float kTwoPi = 6.28318530717958647692f;
  const float kSqrt2 = 1.41421356237309504880f;
  const int half_feats = num_fourier_feats / 2;
  const int total_channels = action_dim + 1;
  const int out_stride = total_channels * num_fourier_feats;
  const ulong total_pairs = (ulong)num_waypoints * (ulong)total_channels * (ulong)half_feats;
  const ulong stride = (ulong)get_global_size(0);
  const float log_max_freq = log(max_freq);
  const float inv_steps = half_feats > 1 ? 1.0f / (float)(half_feats - 1) : 0.0f;

  for (ulong index = get_global_id(0); index < total_pairs; index += stride) {
    const int freq_index = (int)(index % (ulong)half_feats);
    const ulong channel_row = index / (ulong)half_feats;
    const int channel = (int)(channel_row % (ulong)total_channels);
    const int waypoint = (int)(channel_row / (ulong)total_channels);
    const float freq =
        half_feats > 1 ? exp(log_max_freq * (float)freq_index * inv_steps) : 1.0f;
    const float value =
        channel < action_dim
            ? ReadScalar(OMNI_SCALAR(action), (ulong)waypoint * (ulong)action_dim + (ulong)channel)
            : timestep;
    const float angle = value * freq * kTwoPi;
    float cosine_value = 0.0f;
    const float sine_value = sincos(angle, &cosine_value);
    const ulong base =
        (ulong)waypoint * (ulong)out_stride + (ulong)channel * (ulong)num_fourier_feats;
    WriteScalar(base + (ulong)freq_index, sine_value * kSqrt2, OMNI_SCALAR(output));
    WriteScalar(base + (ulong)(half_feats + freq_index), cosine_value * kSqrt2,
                OMNI_SCALAR(output));
  }
}

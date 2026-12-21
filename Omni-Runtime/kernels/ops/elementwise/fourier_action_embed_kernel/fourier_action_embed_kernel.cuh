#pragma once
#include <cstdint>

#include <kernels/common/cuda/kernel_type_utils.h>

namespace omni_runtime {
namespace kernels {
namespace fourier_action_embed_kernel {

// FourierEncoderV2 for Alpamayo PerWaypointActionInProjV2:
// Maps per-waypoint actions [num_waypoints, action_dim] and scalar diffusion timestep to
// [num_waypoints, (action_dim + 1) * num_fourier_feats] with log-spaced frequencies in
// [1, max_freq] and sqrt(2) * [sin(2*pi*f*v), cos(2*pi*f*v)].
template <typename T>
__global__ void FourierActionEmbedImpl(const T *const __restrict__ action, const float timestep,
                                       const int32_t num_waypoints, const int32_t action_dim,
                                       const int32_t num_fourier_feats, const float max_freq,
                                       T *const __restrict__ output) {
  constexpr float kTwoPi = 6.28318530717958647692f;
  constexpr float kSqrt2 = 1.41421356237309504880f;
  const int32_t half_feats = num_fourier_feats / 2;
  const int32_t total_channels = action_dim + 1;
  const int32_t out_stride = total_channels * num_fourier_feats;
  const int64_t total_pairs =
      static_cast<int64_t>(num_waypoints) * total_channels * half_feats;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const float log_max_freq = logf(max_freq);
  const float inv_steps = half_feats > 1 ? 1.0f / static_cast<float>(half_feats - 1) : 0.0f;

  for (; index < total_pairs; index += stride) {
    const int32_t freq_index = static_cast<int32_t>(index % half_feats);
    const int64_t channel_row = index / half_feats;
    const int32_t channel = static_cast<int32_t>(channel_row % total_channels);
    const int32_t waypoint = static_cast<int32_t>(channel_row / total_channels);
    const float freq =
        half_feats > 1 ? expf(log_max_freq * static_cast<float>(freq_index) * inv_steps) : 1.0f;
    const float value =
        channel < action_dim
            ? ToFloat(action[static_cast<int64_t>(waypoint) * action_dim + channel])
            : timestep;
    const float angle = value * freq * kTwoPi;
    float sine_value = 0.0f;
    float cosine_value = 0.0f;
    __sincosf(angle, &sine_value, &cosine_value);
    const int64_t base =
        static_cast<int64_t>(waypoint) * out_stride + channel * num_fourier_feats;
    output[base + freq_index] = FromFloat<T>(sine_value * kSqrt2);
    output[base + half_feats + freq_index] = FromFloat<T>(cosine_value * kSqrt2);
  }
}

} // namespace fourier_action_embed_kernel
} // namespace kernels
} // namespace omni_runtime

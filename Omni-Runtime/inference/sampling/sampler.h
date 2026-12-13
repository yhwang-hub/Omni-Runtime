#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace omni_runtime {
namespace inference {

struct SamplingConfig final {
  float temperature = 0.0F;
  float top_p = 1.0F;
  int32_t top_k = 0;
  float presence_penalty = 0.0F;
};

class GreedySampler final {
public:
  template <typename T>
  bool Sample(const T *const logits, const size_t vocabulary_size, int32_t *const token_id) const;
};

class TokenSampler final {
public:
  bool Sample(const float *const logits, const size_t vocabulary_size,
              const SamplingConfig &config, const std::vector<uint8_t> &present_tokens,
              std::mt19937_64 *const rng, int32_t *const token_id) const;
};

} // namespace inference
} // namespace omni_runtime

extern template bool omni_runtime::inference::GreedySampler::Sample<float>(
    const float *const logits, const size_t vocabulary_size, int32_t *const token_id) const;

/* vim: set expandtab ts=2 sw=2 sts=2 tw=100: */

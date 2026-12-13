#include "Omni-Runtime/inference/sampling/sampler.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <utility>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {

template <typename T>
bool GreedySampler::Sample(const T *const logits, const size_t vocabulary_size,
                           int32_t *const token_id) const {
  OMNI_RETURN_VAL_IF(logits == nullptr || token_id == nullptr || vocabulary_size == 0U, false);
  size_t maximum_index = 0U;
  for (size_t index = 1U; index < vocabulary_size; ++index) {
    if (logits[index] > logits[maximum_index]) {
      maximum_index = index;
    }
  }
  OMNI_RETURN_VAL_IF(maximum_index > static_cast<size_t>(INT32_MAX), false);
  *token_id = static_cast<int32_t>(maximum_index);
  return true;
}

template bool GreedySampler::Sample<float>(const float *const logits, const size_t vocabulary_size,
                                           int32_t *const token_id) const;

bool TokenSampler::Sample(const float *const logits, const size_t vocabulary_size,
                          const SamplingConfig &config, const std::vector<uint8_t> &present_tokens,
                          std::mt19937_64 *const rng, int32_t *const token_id) const {
  OMNI_RETURN_VAL_IF(logits == nullptr || rng == nullptr || token_id == nullptr ||
                         vocabulary_size == 0U ||
                         vocabulary_size > static_cast<size_t>(INT32_MAX),
                     false);
  const bool has_penalty = config.presence_penalty > 0.0F && !present_tokens.empty();
  const auto adjusted_logit = [&](const size_t index) -> float {
    float val = logits[index];
    if (has_penalty && index < present_tokens.size() && present_tokens[index] != 0U) {
      val -= config.presence_penalty;
    }
    return val;
  };

  if (config.temperature <= 0.0F) {
    size_t best_index = 0U;
    float best_val = adjusted_logit(0U);
    for (size_t index = 1U; index < vocabulary_size; ++index) {
      const float val = adjusted_logit(index);
      if (val > best_val) {
        best_val = val;
        best_index = index;
      }
    }
    *token_id = static_cast<int32_t>(best_index);
    return true;
  }

  float max_val = -std::numeric_limits<float>::infinity();
  for (size_t index = 0U; index < vocabulary_size; ++index) {
    const float val = adjusted_logit(index);
    if (std::isfinite(val) && val > max_val) {
      max_val = val;
    }
  }
  OMNI_RETURN_VAL_IF(!std::isfinite(max_val), false);

  const float prune_floor =
      config.top_k > 0 ? -std::numeric_limits<float>::infinity()
                       : (max_val - 16.0F * config.temperature);
  std::vector<std::pair<float, int32_t>> candidates;
  candidates.reserve(config.top_k > 0 ? vocabulary_size : 1024U);
  for (size_t index = 0U; index < vocabulary_size; ++index) {
    const float val = adjusted_logit(index);
    if (std::isfinite(val) && val >= prune_floor) {
      candidates.emplace_back(val, static_cast<int32_t>(index));
    }
  }
  OMNI_RETURN_VAL_IF(candidates.empty(), false);

  const auto by_logit_desc = [](const std::pair<float, int32_t> &a,
                                const std::pair<float, int32_t> &b) {
    if (a.first != b.first) {
      return a.first > b.first;
    }
    return a.second < b.second;
  };

  size_t keep_count = candidates.size();
  if (config.top_k > 0 && static_cast<size_t>(config.top_k) < keep_count) {
    keep_count = static_cast<size_t>(config.top_k);
    std::nth_element(candidates.begin(),
                     candidates.begin() + static_cast<std::ptrdiff_t>(keep_count), candidates.end(),
                     by_logit_desc);
    candidates.resize(keep_count);
  }
  std::sort(candidates.begin(), candidates.end(), by_logit_desc);

  const double inv_temp = 1.0 / static_cast<double>(config.temperature);
  const double max_logit = static_cast<double>(candidates[0U].first);
  std::vector<double> probs(candidates.size(), 0.0);
  double prob_sum = 0.0;
  for (size_t index = 0U; index < candidates.size(); ++index) {
    const double p = std::exp((static_cast<double>(candidates[index].first) - max_logit) * inv_temp);
    probs[index] = p;
    prob_sum += p;
  }
  OMNI_RETURN_VAL_IF(prob_sum <= 0.0, false);

  const double top_p = std::clamp(static_cast<double>(config.top_p), 0.0, 1.0);
  size_t nucleus_count = candidates.size();
  if (top_p > 0.0 && top_p < 1.0) {
    double cumulative = 0.0;
    const double cutoff = top_p * prob_sum;
    for (size_t index = 0U; index < candidates.size(); ++index) {
      cumulative += probs[index];
      if (cumulative >= cutoff) {
        nucleus_count = index + 1U;
        break;
      }
    }
  }

  double active_sum = 0.0;
  for (size_t index = 0U; index < nucleus_count; ++index) {
    active_sum += probs[index];
  }
  std::uniform_real_distribution<double> dist(0.0, active_sum);
  const double draw = dist(*rng);
  double running = 0.0;
  for (size_t index = 0U; index < nucleus_count; ++index) {
    running += probs[index];
    if (draw <= running) {
      *token_id = candidates[index].second;
      return true;
    }
  }
  *token_id = candidates[nucleus_count - 1U].second;
  return true;
}

} // namespace inference
} // namespace omni_runtime

/* vim: set expandtab ts=2 sw=2 sts=2 tw=100: */

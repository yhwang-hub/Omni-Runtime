#include "Omni-Runtime/inference/sampling/sampler.h"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "gtest/gtest.h"

namespace omni_runtime {
namespace inference {
namespace {

TEST(TokenSamplerTest, GreedyAndPresencePenaltyWorkDeterministically) {
  const std::array<float, 4> logits = {1.0F, 5.0F, 4.2F, 0.5F};
  const TokenSampler sampler;
  SamplingConfig config;
  std::vector<uint8_t> present = {0U, 0U, 0U, 0U};
  std::mt19937_64 rng(42U);
  int32_t token = -1;

  ASSERT_TRUE(sampler.Sample(logits.data(), logits.size(), config, present, &rng, &token));
  EXPECT_EQ(token, 1);

  // Presence penalty demotes token 1 (5.0 - 1.5 = 3.5 < 4.2), selecting token 2.
  config.presence_penalty = 1.5F;
  present[1U] = 1U;
  ASSERT_TRUE(sampler.Sample(logits.data(), logits.size(), config, present, &rng, &token));
  EXPECT_EQ(token, 2);
}

TEST(TokenSamplerTest, RespectsTopKTopPAndSeedReproducibility) {
  const std::array<float, 6> logits = {0.1F, 4.0F, 3.8F, 0.2F, 0.0F, -1.0F};
  const TokenSampler sampler;
  SamplingConfig config;
  config.temperature = 0.8F;
  config.top_k = 2;
  config.top_p = 0.95F;
  const std::vector<uint8_t> present(6U, 0U);

  std::mt19937_64 rng_a(12345U);
  std::mt19937_64 rng_b(12345U);
  for (int32_t step = 0; step < 32; ++step) {
    int32_t token_a = -1;
    int32_t token_b = -1;
    ASSERT_TRUE(sampler.Sample(logits.data(), logits.size(), config, present, &rng_a, &token_a));
    ASSERT_TRUE(sampler.Sample(logits.data(), logits.size(), config, present, &rng_b, &token_b));
    EXPECT_EQ(token_a, token_b);
    EXPECT_TRUE(token_a == 1 || token_a == 2);
  }
}

TEST(TokenSamplerTest, RejectsInvalidInputs) {
  const std::array<float, 2> logits = {1.0F, 2.0F};
  const TokenSampler sampler;
  const SamplingConfig config;
  const std::vector<uint8_t> present;
  std::mt19937_64 rng(7U);
  int32_t token = -1;
  EXPECT_FALSE(sampler.Sample(nullptr, logits.size(), config, present, &rng, &token));
  EXPECT_FALSE(sampler.Sample(logits.data(), 0U, config, present, &rng, &token));
  EXPECT_FALSE(sampler.Sample(logits.data(), logits.size(), config, present, nullptr, &token));
  EXPECT_FALSE(sampler.Sample(logits.data(), logits.size(), config, present, &rng, nullptr));
}

} // namespace
} // namespace inference
} // namespace omni_runtime

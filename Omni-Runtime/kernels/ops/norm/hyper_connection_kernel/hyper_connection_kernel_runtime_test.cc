#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/norm/hyper_connection_kernel/hyper_connection_cuda_runtime.h"
#include "kernels/ops/norm/hyper_connection_kernel/hyper_connection_opencl_runtime.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class HyperConnectionBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(HyperConnectionBackendTest, test::BackendTypes);

TYPED_TEST(HyperConnectionBackendTest, GroupedNormMixAndCombineMatchReference) {
  constexpr int32_t kTokens = 2;
  constexpr int32_t kHcCount = 4;
  constexpr int32_t kHidden = 64;
  constexpr float kEpsilon = 1.0e-6F;
  const auto input = test::BackendInput<TypeParam>(kTokens * kHidden, 3);
  std::vector<float> norm_weight(kHcCount * kHidden, 1.0F);
  for (size_t i = 0U; i < norm_weight.size(); ++i) {
    norm_weight[i] = 1.0F + 0.01F * static_cast<float>(i % 17U);
  }
  const auto mix_weights = test::BackendInput<TypeParam>(kTokens * kHcCount * kHidden, 7);
  const auto inject = test::BackendInput<TypeParam>(kTokens * kHcCount, 11);

  std::vector<float> expected_combined(kTokens * kHcCount * kHidden, 0.0F);
  for (int32_t t = 0; t < kTokens; ++t) {
    std::vector<float> normed(kHcCount * kHidden, 0.0F);
    for (int32_t c = 0; c < kHcCount; ++c) {
      double sq = 0.0;
      for (int32_t d = 0; d < kHidden; ++d) {
        const float v = test::BackendFloat(input[t * kHidden + d]);
        sq += static_cast<double>(v) * v;
      }
      const float inv = 1.0F / std::sqrt(static_cast<float>(sq / kHidden) + kEpsilon);
      for (int32_t d = 0; d < kHidden; ++d) {
        const float v = test::BackendFloat(input[t * kHidden + d]);
        normed[c * kHidden + d] =
            test::BackendRound<TypeParam>(v * inv * norm_weight[c * kHidden + d]);
      }
    }
    std::vector<float> mixed(kHidden, 0.0F);
    for (int32_t d = 0; d < kHidden; ++d) {
      float acc = 0.0F;
      for (int32_t c = 0; c < kHcCount; ++c) {
        const float w = test::BackendFloat(mix_weights[(t * kHcCount + c) * kHidden + d]);
        const float g = 1.0F / (1.0F + std::exp(-w));
        acc += g * normed[c * kHidden + d];
      }
      mixed[d] = test::BackendRound<TypeParam>(acc / static_cast<float>(kHcCount));
    }
    for (int32_t c = 0; c < kHcCount; ++c) {
      const float inj_val =
          test::BackendFloat(inject[t * kHcCount + c]) / static_cast<float>(kHcCount);
      const float scale = 2.0F / (1.0F + std::exp(-inj_val));
      for (int32_t d = 0; d < kHidden; ++d) {
        const float res = test::BackendFloat(input[t * kHidden + d]);
        expected_combined[(t * kHcCount + c) * kHidden + d] =
            test::BackendRound<TypeParam>(res + mixed[d] * scale);
      }
    }
  }

  for (size_t device = 0U; device < this->devices().size(); ++device) {
    test::BackendTensor<TypeParam> x;
    test::BackendTensor<TypeParam> expanded;
    test::BackendTensor<TypeParam> normed;
    test::BackendTensor<TypeParam> w_mix;
    test::BackendTensor<TypeParam> mixed;
    test::BackendTensor<TypeParam> inj;
    test::BackendTensor<float> w_norm;
    ASSERT_TRUE(x.Initialize(this->devices()[device], input));
    ASSERT_TRUE(expanded.Initialize(this->devices()[device],
                                    std::vector<TypeParam>(kTokens * kHcCount * kHidden)));
    ASSERT_TRUE(normed.Initialize(this->devices()[device],
                                  std::vector<TypeParam>(kTokens * kHcCount * kHidden)));
    ASSERT_TRUE(w_mix.Initialize(this->devices()[device], mix_weights));
    ASSERT_TRUE(mixed.Initialize(this->devices()[device], std::vector<TypeParam>(kTokens * kHidden)));
    ASSERT_TRUE(inj.Initialize(this->devices()[device], inject));
    ASSERT_TRUE(w_norm.Initialize(this->devices()[device], norm_weight));

    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::HyperConnectionExpand{.input = x.view(),
                                       .token_count = kTokens,
                                       .hc_count = kHcCount,
                                       .hidden_size = kHidden,
                                       .output = expanded.view()}));
    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::GroupedRmsNorm{.input = expanded.view(),
                                .weight = w_norm.view(),
                                .rows = kTokens,
                                .groups = kHcCount,
                                .group_size = kHidden,
                                .epsilon = kEpsilon,
                                .output = normed.view()}));
    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::HyperConnectionMixReduce{.normed = normed.view(),
                                          .weights = w_mix.view(),
                                          .token_count = kTokens,
                                          .hc_count = kHcCount,
                                          .hidden_size = kHidden,
                                          .output = mixed.view()}));
    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::HyperConnectionCombine{.residual = expanded.view(),
                                        .block_output = mixed.view(),
                                        .inject = inj.view(),
                                        .token_count = kTokens,
                                        .hc_count = kHcCount,
                                        .hidden_size = kHidden,
                                        .output = expanded.view()}));
    std::vector<float> actual;
    ASSERT_TRUE(expanded.ReadFloats(&actual));
    test::ExpectBackendClose(actual, expected_combined, test::BackendMathTolerance<TypeParam>());
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

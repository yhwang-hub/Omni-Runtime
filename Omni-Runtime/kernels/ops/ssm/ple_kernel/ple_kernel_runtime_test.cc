#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/ssm/ple_kernel/ple_cuda_runtime.h"
#include "kernels/ops/ssm/ple_kernel/ple_opencl_runtime.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class PleBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(PleBackendTest, test::BackendTypes);

TYPED_TEST(PleBackendTest, GateValueAndDilatedConvMatchReference) {
  constexpr int32_t kTokens = 4;
  constexpr int32_t kHcCount = 2;
  constexpr int32_t kHidden = 32;
  constexpr int32_t kChannels = kHcCount * kHidden;
  constexpr int32_t kKernel = 4;
  constexpr int32_t kDilation = 3;
  constexpr int32_t kStateLen = (kKernel - 1) * kDilation;

  const auto key = test::BackendInput<TypeParam>(kTokens * kChannels, 3);
  const auto query = test::BackendInput<TypeParam>(kTokens * kChannels, 5);
  const auto value = test::BackendInput<TypeParam>(kTokens * kHidden, 7);
  std::vector<float> expected_gated(kTokens * kChannels, 0.0F);
  for (int32_t t = 0; t < kTokens; ++t) {
    for (int32_t c = 0; c < kHcCount; ++c) {
      float dot = 0.0F;
      for (int32_t d = 0; d < kHidden; ++d) {
        const size_t idx = (t * kHcCount + c) * kHidden + d;
        dot += test::BackendFloat(key[idx]) * test::BackendFloat(query[idx]);
      }
      const float scaled = dot / std::sqrt(static_cast<float>(kHidden));
      const float s = std::copysign(std::sqrt(std::max(std::fabs(scaled), 1.0e-6F)), scaled);
      const float g = 1.0F / (1.0F + std::exp(-s));
      for (int32_t d = 0; d < kHidden; ++d) {
        expected_gated[(t * kHcCount + c) * kHidden + d] =
            test::BackendRound<TypeParam>(g * test::BackendFloat(value[t * kHidden + d]));
      }
    }
  }

  std::vector<float> conv_weight(kChannels * kKernel, 0.1F);
  std::vector<float> expected_hidden(kTokens * kChannels, 0.0F);
  for (int32_t c = 0; c < kChannels; ++c) {
    for (int32_t t = 0; t < kTokens; ++t) {
      float acc = 0.0F;
      for (int32_t k = 0; k < kKernel; ++k) {
        const int32_t src_t = t - (kKernel - 1 - k) * kDilation;
        if (src_t >= 0) {
          acc += expected_gated[src_t * kChannels + c] * conv_weight[c * kKernel + k];
        }
      }
      const float silu = acc / (1.0F + std::exp(-acc));
      expected_hidden[t * kChannels + c] =
          test::BackendRound<TypeParam>(expected_gated[t * kChannels + c] + silu);
    }
  }

  for (size_t device = 0U; device < this->devices().size(); ++device) {
    test::BackendTensor<TypeParam> k_buf;
    test::BackendTensor<TypeParam> q_buf;
    test::BackendTensor<TypeParam> v_buf;
    test::BackendTensor<TypeParam> gated_buf;
    test::BackendTensor<TypeParam> hidden_buf;
    test::BackendTensor<float> w_buf;
    test::BackendTensor<float> state_buf;
    ASSERT_TRUE(k_buf.Initialize(this->devices()[device], key));
    ASSERT_TRUE(q_buf.Initialize(this->devices()[device], query));
    ASSERT_TRUE(v_buf.Initialize(this->devices()[device], value));
    ASSERT_TRUE(gated_buf.Initialize(this->devices()[device], std::vector<TypeParam>(kTokens * kChannels)));
    ASSERT_TRUE(hidden_buf.Initialize(this->devices()[device], std::vector<TypeParam>(kTokens * kChannels)));
    ASSERT_TRUE(w_buf.Initialize(this->devices()[device], conv_weight));
    ASSERT_TRUE(state_buf.Initialize(this->devices()[device], std::vector<float>(kChannels * kStateLen, 0.0F)));

    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::PleGateValue{.key = k_buf.view(),
                              .query = q_buf.view(),
                              .value = v_buf.view(),
                              .token_count = kTokens,
                              .hc_count = kHcCount,
                              .hidden_size = kHidden,
                              .output = gated_buf.view()}));
    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::DilatedCausalConv1dAdd{.input = gated_buf.view(),
                                        .residual = gated_buf.view(),
                                        .weight = w_buf.view(),
                                        .state = state_buf.view(),
                                        .token_count = kTokens,
                                        .channels = kChannels,
                                        .kernel_size = kKernel,
                                        .dilation = kDilation,
                                        .hidden_state = hidden_buf.view()}));
    std::vector<float> actual;
    ASSERT_TRUE(hidden_buf.ReadFloats(&actual));
    test::ExpectBackendClose(actual, expected_hidden, test::BackendMathTolerance<TypeParam>());
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/moe/moe_kernel/moe_cuda_runtime.h"
#include "kernels/ops/moe/moe_kernel/moe_opencl_runtime.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class MoeBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(MoeBackendTest, test::BackendTypes);

TYPED_TEST(MoeBackendTest, TopkRouterAndSharedExpertGateMatchReference) {
  constexpr int32_t kTokens = 2;
  constexpr int32_t kExperts = 8;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kHidden = 64;
  std::vector<TypeParam> logits(kTokens * kExperts);
  for (int32_t t = 0; t < kTokens; ++t) {
    for (int32_t e = 0; e < kExperts; ++e) {
      logits[t * kExperts + e] =
          test::BackendValue<TypeParam>(static_cast<float>((e + t * 3) % kExperts) * 0.25F);
    }
  }
  const auto routed = test::BackendInput<TypeParam>(kTokens * kHidden, 3);
  const auto shared = test::BackendInput<TypeParam>(kTokens * kHidden, 7);
  const auto gate_logit = test::BackendInput<TypeParam>(kTokens, 11);

  std::vector<float> expected_out(kTokens * kHidden, 0.0F);
  for (int32_t t = 0; t < kTokens; ++t) {
    const float g = 1.0F / (1.0F + std::exp(-test::BackendFloat(gate_logit[t])));
    for (int32_t d = 0; d < kHidden; ++d) {
      const size_t idx = t * kHidden + d;
      expected_out[idx] = test::BackendRound<TypeParam>(
          test::BackendFloat(routed[idx]) + g * test::BackendFloat(shared[idx]));
    }
  }

  for (size_t device = 0U; device < this->devices().size(); ++device) {
    test::BackendTensor<TypeParam> logits_buf;
    test::BackendTensor<int32_t> ids_buf;
    test::BackendTensor<float> weights_buf;
    test::BackendTensor<TypeParam> routed_buf;
    test::BackendTensor<TypeParam> shared_buf;
    test::BackendTensor<TypeParam> gate_buf;
    test::BackendTensor<TypeParam> out_buf;
    ASSERT_TRUE(logits_buf.Initialize(this->devices()[device], logits));
    ASSERT_TRUE(ids_buf.Initialize(this->devices()[device], std::vector<int32_t>(kTokens * kTopK)));
    ASSERT_TRUE(
        weights_buf.Initialize(this->devices()[device], std::vector<float>(kTokens * kTopK)));
    ASSERT_TRUE(routed_buf.Initialize(this->devices()[device], routed));
    ASSERT_TRUE(shared_buf.Initialize(this->devices()[device], shared));
    ASSERT_TRUE(gate_buf.Initialize(this->devices()[device], gate_logit));
    ASSERT_TRUE(out_buf.Initialize(this->devices()[device], std::vector<TypeParam>(kTokens * kHidden)));

    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::MoeTopkRouter{.logits = logits_buf.view(),
                               .token_count = kTokens,
                               .expert_count = kExperts,
                               .top_k = kTopK,
                               .is_renormalize = true,
                               .expert_ids = ids_buf.view(),
                               .expert_weights = weights_buf.view()}));
    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::SharedExpertGateAdd{.routed_output = routed_buf.view(),
                                     .shared_output = shared_buf.view(),
                                     .gate_logit = gate_buf.view(),
                                     .token_count = kTokens,
                                     .hidden_size = kHidden,
                                     .output = out_buf.view()}));
    std::vector<float> actual;
    ASSERT_TRUE(out_buf.ReadFloats(&actual));
    test::ExpectBackendClose(actual, expected_out, test::BackendMathTolerance<TypeParam>());
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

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

TYPED_TEST(MoeBackendTest, Nvfp4FfnVerifyMatchesSingleTokenAndReference) {
  if constexpr (!std::is_same_v<TypeParam, backend::BFloat16>) {
    return;
  }
  constexpr int32_t kTokens = 8;
  constexpr int32_t kExperts = 64;
  constexpr int32_t kTopK = 8;
  constexpr int32_t kHidden = 2048;
  constexpr int32_t kInter = 512;
  const uint64_t gate_up_bytes =
      static_cast<uint64_t>(kExperts) * kInter * (kHidden / 64U) * 36U;
  const uint64_t down_bytes =
      static_cast<uint64_t>(kExperts) * kHidden * (kInter / 64U) * 36U;

  std::vector<uint8_t> gate_w(gate_up_bytes);
  std::vector<uint8_t> up_w(gate_up_bytes);
  std::vector<uint8_t> down_w(down_bytes);
  for (uint64_t i = 0; i < gate_up_bytes; ++i) {
    const uint64_t pos = i % 36U;
    gate_w[i] = pos < 4U ? 0x38U : static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
    up_w[i] = pos < 4U ? 0x38U : static_cast<uint8_t>((i * 53U + 7U) & 0xFFU);
  }
  for (uint64_t i = 0; i < down_bytes; ++i) {
    const uint64_t pos = i % 36U;
    down_w[i] = pos < 4U ? 0x38U : static_cast<uint8_t>((i * 29U + 13U) & 0xFFU);
  }
  std::vector<float> scales(kExperts);
  for (int32_t e = 0; e < kExperts; ++e) {
    scales[e] = 0.05F + 0.013F * static_cast<float>((e * 7 + 3) % 19);
  }
  const auto input = test::BackendInput<TypeParam>(kTokens * kHidden, 5);
  // Cover mixed overlap (match_count 1..8) AND unique_count == 64.
  std::vector<int32_t> expert_ids(kTokens * kTopK);
  std::vector<float> expert_weights(kTokens * kTopK);
  for (int32_t t = 0; t < kTokens; ++t) {
    for (int32_t k = 0; k < kTopK; ++k) {
      expert_ids[t * kTopK + k] = (k == 0) ? 7 : ((k == 1) ? (t / 2 + 12) : (t * kTopK + k) % kExperts);
      expert_weights[t * kTopK + k] = 0.05F + 0.02F * static_cast<float>(k);
    }
  }

  for (size_t device = 0U; device < this->devices().size(); ++device) {
    if (this->devices()[device]->kind() != backend::BackendKind::kCuda) {
      continue;
    }
    auto make_buf = [&](const auto &vec) {
      return memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], vec);
    };
    auto in_buf = make_buf(input);
    auto ids_buf = make_buf(expert_ids);
    auto w_buf = make_buf(expert_weights);
    auto gw_buf = make_buf(gate_w);
    auto uw_buf = make_buf(up_w);
    auto dw_buf = make_buf(down_w);
    auto sc_buf = make_buf(scales);
    auto inter_buf = make_buf(std::vector<float>(kTokens * kTopK * kInter, 0.0F));
    auto out_verify_buf = make_buf(std::vector<TypeParam>(kTokens * kHidden));
    ASSERT_TRUE(in_buf && ids_buf && w_buf && gw_buf && uw_buf && dw_buf && sc_buf && inter_buf &&
                out_verify_buf);

    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::MoeNvfp4Ffn{.input = in_buf->view(),
                             .expert_ids = ids_buf->view(),
                             .expert_weights = w_buf->view(),
                             .gate_weight = gw_buf->view(),
                             .gate_scales = sc_buf->view(),
                             .up_weight = uw_buf->view(),
                             .up_scales = sc_buf->view(),
                             .down_weight = dw_buf->view(),
                             .down_scales = sc_buf->view(),
                             .intermediate = inter_buf->view(),
                             .token_count = kTokens,
                             .expert_count = kExperts,
                             .top_k = kTopK,
                             .hidden_size = kHidden,
                             .intermediate_size = kInter,
                             .output = out_verify_buf->view()}));
    std::vector<TypeParam> verify_raw(kTokens * kHidden);
    ASSERT_TRUE(out_verify_buf->CopyToHost(verify_raw.size() * sizeof(TypeParam), verify_raw.data()));
    std::vector<float> verify_out(kTokens * kHidden);
    for (size_t i = 0; i < verify_raw.size(); ++i) {
      verify_out[i] = test::BackendFloat(verify_raw[i]);
    }

    // Compare against M=1 single-token decode path token by token.
    std::vector<float> single_out(kTokens * kHidden, 0.0F);
    for (int32_t t = 0; t < kTokens; ++t) {
      std::vector<TypeParam> in1(input.begin() + t * kHidden, input.begin() + (t + 1) * kHidden);
      std::vector<int32_t> ids1(expert_ids.begin() + t * kTopK,
                                expert_ids.begin() + (t + 1) * kTopK);
      std::vector<float> w1(expert_weights.begin() + t * kTopK,
                            expert_weights.begin() + (t + 1) * kTopK);
      auto in1_buf = make_buf(in1);
      auto ids1_buf = make_buf(ids1);
      auto w1_buf = make_buf(w1);
      auto inter1_buf = make_buf(std::vector<float>(kTopK * kInter, 0.0F));
      auto out1_buf = make_buf(std::vector<TypeParam>(kHidden));
      ASSERT_TRUE(this->devices()[device]->Compute(
          test::BackendType<TypeParam>(),
          backend::MoeNvfp4Ffn{.input = in1_buf->view(),
                               .expert_ids = ids1_buf->view(),
                               .expert_weights = w1_buf->view(),
                               .gate_weight = gw_buf->view(),
                               .gate_scales = sc_buf->view(),
                               .up_weight = uw_buf->view(),
                               .up_scales = sc_buf->view(),
                               .down_weight = dw_buf->view(),
                               .down_scales = sc_buf->view(),
                               .intermediate = inter1_buf->view(),
                               .token_count = 1,
                               .expert_count = kExperts,
                               .top_k = kTopK,
                               .hidden_size = kHidden,
                               .intermediate_size = kInter,
                               .output = out1_buf->view()}));
      std::vector<TypeParam> row_raw(kHidden);
      ASSERT_TRUE(out1_buf->CopyToHost(row_raw.size() * sizeof(TypeParam), row_raw.data()));
      for (int32_t d = 0; d < kHidden; ++d) {
        single_out[t * kHidden + d] = test::BackendFloat(row_raw[d]);
      }
    }
    float max_diff_v_vs_s = 0.0F;
    int32_t exact_diff_cnt = 0;
    for (size_t i = 0; i < verify_out.size(); ++i) {
      const float d = std::fabs(verify_out[i] - single_out[i]);
      if (d > max_diff_v_vs_s) {
        max_diff_v_vs_s = d;
      }
      if (d > 0.0F) {
        ++exact_diff_cnt;
      }
    }
    std::printf("[MoeNvfp4Parity] unique=64 max_abs_diff(M=8 vs M=1)=%.6g, diff_elems=%d/%zu\n",
                max_diff_v_vs_s, exact_diff_cnt, verify_out.size());
    EXPECT_LT(max_diff_v_vs_s, 1e-2F);
    test::ExpectBackendClose(verify_out, single_out, test::BackendMathTolerance<TypeParam>());

    // Also test overlapping experts with CUDA Graph capture (M=2 -> M=8 -> M=2).
    std::vector<int32_t> overlap_ids(kTokens * kTopK);
    for (int32_t t = 0; t < kTokens; ++t) {
      for (int32_t k = 0; k < kTopK; ++k) {
        overlap_ids[t * kTopK + k] = (t / 2 + k * 3) % kExperts;
      }
    }
    auto ov_ids_buf = make_buf(overlap_ids);
    ASSERT_TRUE(ov_ids_buf != nullptr);
    backend::ComputeNode node2;
    node2.operation = backend::MoeNvfp4Ffn{.input = in_buf->view(),
                                           .expert_ids = ov_ids_buf->view(),
                                           .expert_weights = w_buf->view(),
                                           .gate_weight = gw_buf->view(),
                                           .gate_scales = sc_buf->view(),
                                           .up_weight = uw_buf->view(),
                                           .up_scales = sc_buf->view(),
                                           .down_weight = dw_buf->view(),
                                           .down_scales = sc_buf->view(),
                                           .intermediate = inter_buf->view(),
                                           .token_count = 2,
                                           .expert_count = kExperts,
                                           .top_k = kTopK,
                                           .hidden_size = kHidden,
                                           .intermediate_size = kInter,
                                           .output = out_verify_buf->view()};
    backend::ComputeNode node8 = node2;
    std::get<backend::MoeNvfp4Ffn>(node8.operation).token_count = 8;
    std::unique_ptr<backend::ExecutionPlan> plan2;
    std::unique_ptr<backend::ExecutionPlan> plan8;
    backend::Allocation rb2 = out_verify_buf->allocation();
    rb2.size_bytes = 2U * kHidden * sizeof(TypeParam);
    backend::Allocation rb8 = out_verify_buf->allocation();
    rb8.size_bytes = 8U * kHidden * sizeof(TypeParam);
    ASSERT_TRUE(this->devices()[device]->CreateExecutionPlan(
        test::BackendType<TypeParam>(), {node2}, rb2, &plan2));
    ASSERT_TRUE(this->devices()[device]->CreateExecutionPlan(
        test::BackendType<TypeParam>(), {node8}, rb8, &plan8));
    std::vector<TypeParam> out8_raw(8U * kHidden);
    std::vector<TypeParam> out2_raw(2U * kHidden);
    double ms = 0.0;
    ASSERT_TRUE(plan8->Run(rb8.size_bytes, out8_raw.data(), &ms));
    ASSERT_TRUE(plan2->Run(rb2.size_bytes, out2_raw.data(), &ms));
    float max_diff_2_vs_8 = 0.0F;
    for (size_t i = 0; i < out2_raw.size(); ++i) {
      max_diff_2_vs_8 = std::max(
          max_diff_2_vs_8, std::fabs(test::BackendFloat(out2_raw[i]) - test::BackendFloat(out8_raw[i])));
    }
    std::printf("[MoeNvfp4Parity] graph(M=2 after M=8) max_abs_diff=%.6g\n", max_diff_2_vs_8);
    EXPECT_LT(max_diff_2_vs_8, 1e-2F);
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "kernels/backend_test_utils.h"
#include "kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_runtime_utils.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

float DecodeFp8E4M3Host(const uint8_t code) {
  const int32_t magnitude = code & 127U;
  const int32_t exponent = magnitude >> 3;
  const int32_t mantissa = magnitude & 7;
  const float value =
      exponent == 0 ? mantissa / 512.0F : std::ldexp(1.0F + mantissa / 8.0F, exponent - 7);
  return (code & 128U) != 0U ? -value : value;
}

class Fp8GemmBackendTest : public test::BackendParityFixture {};

TEST_F(Fp8GemmBackendTest, MatchesReferenceAcrossDecodeVerifyAndPrefillShapes) {
  constexpr int32_t kInner = 256;
  constexpr int32_t kColumns = 128;
  std::vector<uint8_t> weights(static_cast<size_t>(kColumns) * kInner);
  for (int32_t c = 0; c < kColumns; ++c) {
    for (int32_t k = 0; k < kInner; ++k) {
      const uint8_t sign = (((c * 13 + k * 7) >> 2) & 1) != 0 ? 0x80U : 0x00U;
      const uint8_t code = static_cast<uint8_t>(0x20U + ((c * 5 + k * 3) % 32));
      weights[static_cast<size_t>(c) * kInner + k] = static_cast<uint8_t>(sign | code);
    }
  }
  const std::vector<float> weight_scales = {0.25F, 0.5F};
  for (const auto &device : devices()) {
    if (device->kind() != backend::BackendKind::kCuda) {
      continue;
    }
    SCOPED_TRACE(backend::BackendName(device->kind()));
    test::BackendTensor<uint8_t> w;
    test::BackendTensor<float> s;
    ASSERT_TRUE(w.Initialize(device, weights));
    ASSERT_TRUE(s.Initialize(device, weight_scales));
    for (const int32_t rows : {1, 4, 16, 32, 65, 129}) {
      SCOPED_TRACE(rows);
      std::vector<backend::BFloat16> input(static_cast<size_t>(rows) * kInner);
      for (int32_t r = 0; r < rows; ++r) {
        for (int32_t k = 0; k < kInner; ++k) {
          const float v = std::sin(static_cast<float>(r * 17 + k) * 0.03F) * 2.0F;
          input[static_cast<size_t>(r) * kInner + k] = test::BackendValue<backend::BFloat16>(v);
        }
      }
      test::BackendTensor<backend::BFloat16> x;
      test::BackendTensor<backend::BFloat16> y;
      ASSERT_TRUE(x.Initialize(device, input));
      ASSERT_TRUE(y.Initialize(
          device, std::vector<backend::BFloat16>(static_cast<size_t>(rows) * kColumns)));
      const backend::Fp8GemmLinear op{
          .input = x.view(),
          .weight = w.view(),
          .weight_scales = s.view(),
          .rows = rows,
          .inner = kInner,
          .columns = kColumns,
          .output = y.view(),
      };
      ASSERT_TRUE(device->Compute(backend::ScalarType::kBFloat16, op));
      std::vector<float> actual;
      ASSERT_TRUE(y.ReadFloats(&actual));
      double dot_ab = 0.0;
      double norm_a = 0.0;
      double norm_b = 0.0;
      for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < kColumns; ++c) {
          double expected = 0.0;
          for (int32_t b = 0; b < kInner / 128; ++b) {
            double block_sum = 0.0;
            for (int32_t k = 0; k < 128; ++k) {
              const float xv = test::BackendFloat(input[static_cast<size_t>(r) * kInner + b * 128 + k]);
              const float wv =
                  DecodeFp8E4M3Host(weights[static_cast<size_t>(c) * kInner + b * 128 + k]);
              block_sum += static_cast<double>(xv) * static_cast<double>(wv);
            }
            expected += block_sum * static_cast<double>(weight_scales[static_cast<size_t>(b)]);
          }
          const double got = static_cast<double>(actual[static_cast<size_t>(r) * kColumns + c]);
          dot_ab += expected * got;
          norm_a += expected * expected;
          norm_b += got * got;
        }
      }
      const double cosine = dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b));
      EXPECT_GT(cosine, 0.994) << "rows=" << rows;
    }
  }
}

TEST_F(Fp8GemmBackendTest, CapturedFusedGateUpSwiGluAndSharedQuantMatchDirect) {
  constexpr int32_t kInner = 256;
  constexpr int32_t kColumns = 128;
  std::vector<uint8_t> gw(static_cast<size_t>(kColumns) * kInner);
  std::vector<uint8_t> uw(static_cast<size_t>(kColumns) * kInner);
  for (size_t i = 0U; i < gw.size(); ++i) {
    gw[i] = static_cast<uint8_t>((((i * 7U) & 1U) ? 0x80U : 0x00U) | (0x20U + (i % 24U)));
    uw[i] = static_cast<uint8_t>((((i * 11U) & 1U) ? 0x80U : 0x00U) | (0x24U + (i % 20U)));
  }
  const std::vector<float> gs = {0.25F, 0.5F};
  const std::vector<float> us = {0.35F, 0.2F};
  for (const auto &device : devices()) {
    if (device->kind() != backend::BackendKind::kCuda) {
      continue;
    }
    test::BackendTensor<uint8_t> w_gate;
    test::BackendTensor<uint8_t> w_up;
    test::BackendTensor<float> s_gate;
    test::BackendTensor<float> s_up;
    ASSERT_TRUE(w_gate.Initialize(device, gw));
    ASSERT_TRUE(w_up.Initialize(device, uw));
    ASSERT_TRUE(s_gate.Initialize(device, gs));
    ASSERT_TRUE(s_up.Initialize(device, us));

    // Test 1: Captured Fused Gate+Up+SwiGLU (M=1, M=8) & Shared-Input Quantization Dedup (M=128).
    for (const int32_t rows : {1, 8, 128}) {
      SCOPED_TRACE(rows);
      std::vector<backend::BFloat16> input(static_cast<size_t>(rows) * kInner);
      for (size_t i = 0U; i < input.size(); ++i) {
        input[i] = test::BackendValue<backend::BFloat16>(std::sin(static_cast<float>(i) * 0.05F));
      }
      test::BackendTensor<backend::BFloat16> x;
      test::BackendTensor<backend::BFloat16> g_direct;
      test::BackendTensor<backend::BFloat16> u_direct;
      test::BackendTensor<backend::BFloat16> g_plan;
      test::BackendTensor<backend::BFloat16> u_plan;
      ASSERT_TRUE(x.Initialize(device, input));
      ASSERT_TRUE(g_direct.Initialize(
          device, std::vector<backend::BFloat16>(static_cast<size_t>(rows) * kColumns)));
      ASSERT_TRUE(u_direct.Initialize(
          device, std::vector<backend::BFloat16>(static_cast<size_t>(rows) * kColumns)));
      ASSERT_TRUE(g_plan.Initialize(
          device, std::vector<backend::BFloat16>(static_cast<size_t>(rows) * kColumns)));
      ASSERT_TRUE(u_plan.Initialize(
          device, std::vector<backend::BFloat16>(static_cast<size_t>(rows) * kColumns)));

      const backend::Fp8GemmLinear op_g_dir{.input = x.view(),
                                            .weight = w_gate.view(),
                                            .weight_scales = s_gate.view(),
                                            .rows = rows,
                                            .inner = kInner,
                                            .columns = kColumns,
                                            .output = g_direct.view()};
      const backend::Fp8GemmLinear op_u_dir{.input = x.view(),
                                            .weight = w_up.view(),
                                            .weight_scales = s_up.view(),
                                            .rows = rows,
                                            .inner = kInner,
                                            .columns = kColumns,
                                            .output = u_direct.view()};
      const backend::SwiGLU op_sw_dir{.gate = g_direct.view(),
                                      .up = u_direct.view(),
                                      .element_count = static_cast<uint64_t>(rows) * kColumns,
                                      .output = g_direct.view()};
      ASSERT_TRUE(device->Compute(backend::ScalarType::kBFloat16, op_g_dir));
      ASSERT_TRUE(device->Compute(backend::ScalarType::kBFloat16, op_u_dir));
      ASSERT_TRUE(device->Compute(backend::ScalarType::kBFloat16, op_sw_dir));
      std::vector<float> expected;
      ASSERT_TRUE(g_direct.ReadFloats(&expected));

      const backend::Fp8GemmLinear op_g_pl{.input = x.view(),
                                           .weight = w_gate.view(),
                                           .weight_scales = s_gate.view(),
                                           .rows = rows,
                                           .inner = kInner,
                                           .columns = kColumns,
                                           .output = g_plan.view()};
      const backend::Fp8GemmLinear op_u_pl{.input = x.view(),
                                           .weight = w_up.view(),
                                           .weight_scales = s_up.view(),
                                           .rows = rows,
                                           .inner = kInner,
                                           .columns = kColumns,
                                           .output = u_plan.view()};
      const backend::SwiGLU op_sw_pl{.gate = g_plan.view(),
                                     .up = u_plan.view(),
                                     .element_count = static_cast<uint64_t>(rows) * kColumns,
                                     .output = g_plan.view()};
      std::unique_ptr<backend::ExecutionPlan> plan;
      const backend::Allocation readback{.data = g_plan.view().data,
                                         .size_bytes = g_plan.view().size_bytes,
                                         .memory_kind = backend::MemoryKind::kDeviceView,
                                         .offset_bytes = g_plan.view().offset_bytes};
      ASSERT_TRUE(device->CreateExecutionPlan(
          backend::ScalarType::kBFloat16,
          std::vector<backend::ComputeOperation>{op_g_pl, op_u_pl, op_sw_pl}, readback, &plan));
      std::vector<backend::BFloat16> actual_bf16(static_cast<size_t>(rows) * kColumns);
      double elapsed_ms = 0.0;
      ASSERT_TRUE(plan->Run(actual_bf16.size() * sizeof(backend::BFloat16), actual_bf16.data(),
                            &elapsed_ms));
      std::vector<float> actual(actual_bf16.size());
      for (size_t i = 0U; i < actual_bf16.size(); ++i) {
        actual[i] = test::BackendFloat(actual_bf16[i]);
      }
      test::ExpectBackendClose(actual, expected, {2.0e-2F, 2.0e-2F});
    }
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

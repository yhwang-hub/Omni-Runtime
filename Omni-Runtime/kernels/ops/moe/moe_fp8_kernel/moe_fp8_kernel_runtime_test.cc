#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/moe/moe_fp8_kernel/moe_fp8_cuda_runtime.h"
#include "kernels/ops/moe/moe_fp8_kernel/moe_fp8_opencl_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace backend_runtime_test {
namespace {

float DecodeFp8Host(const uint8_t code) {
  const uint32_t magnitude = static_cast<uint32_t>(code & 127U);
  if (magnitude == 0U || magnitude == 127U) {
    return 0.0F;
  }
  const uint32_t exponent = magnitude >> 3U;
  const uint32_t mantissa = magnitude & 7U;
  float value = 0.0F;
  if (exponent == 0U) {
    value = static_cast<float>(mantissa) * 0.001953125F;
  } else {
    value = std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F,
                       static_cast<int32_t>(exponent) - 7);
  }
  return (code & 128U) != 0U ? -value : value;
}

uint8_t MakeSmallFp8Code(const int32_t seed) {
  // Deterministic non-NaN E4M3FN values in [-4.0, 4.0] (exponent 4..9, mantissa 0..7).
  const uint32_t sign = (static_cast<uint32_t>(seed) & 1U) << 7U;
  const uint32_t exp = 4U + (static_cast<uint32_t>(seed >> 1) % 5U);
  const uint32_t man = static_cast<uint32_t>(seed >> 4) & 7U;
  return static_cast<uint8_t>(sign | (exp << 3U) | man);
}

template <typename T> class MoeFp8BackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(MoeFp8BackendTest, test::BackendTypes);

TYPED_TEST(MoeFp8BackendTest, MatchesReferenceAcrossDecodeVerifyAndPrefillRegimes) {
  constexpr int32_t kExperts = 4;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kHidden = 256;
  constexpr int32_t kInter = 128;

  const size_t gu_size = static_cast<size_t>(kExperts) * kInter * kHidden;
  const size_t gu_scales_size = static_cast<size_t>(kExperts) * (kInter / 128) * (kHidden / 128);
  const size_t dn_size = static_cast<size_t>(kExperts) * kHidden * kInter;
  const size_t dn_scales_size = static_cast<size_t>(kExperts) * (kHidden / 128) * (kInter / 128);

  std::vector<uint8_t> gate_w(gu_size);
  std::vector<uint8_t> up_w(gu_size);
  std::vector<uint8_t> down_w(dn_size);
  for (size_t i = 0U; i < gu_size; ++i) {
    gate_w[i] = MakeSmallFp8Code(static_cast<int32_t>(i * 7U + 3U));
    up_w[i] = MakeSmallFp8Code(static_cast<int32_t>(i * 11U + 5U));
  }
  for (size_t i = 0U; i < dn_size; ++i) {
    down_w[i] = MakeSmallFp8Code(static_cast<int32_t>(i * 13U + 1U));
  }
  std::vector<float> gate_s(gu_scales_size);
  std::vector<float> up_s(gu_scales_size);
  std::vector<float> down_s(dn_scales_size);
  for (size_t i = 0U; i < gu_scales_size; ++i) {
    gate_s[i] = 0.02F + 0.005F * static_cast<float>(i % 5U);
    up_s[i] = 0.015F + 0.004F * static_cast<float>((i + 2U) % 5U);
  }
  for (size_t i = 0U; i < dn_scales_size; ++i) {
    down_s[i] = 0.018F + 0.003F * static_cast<float>((i + 1U) % 5U);
  }

  // Test M=1 (decode), M=4 (grouped verify), M=12 (stream prefill), M=64 (FP8 MMA prefill).
  for (const int32_t tokens : {1, 4, 12, 64}) {
    SCOPED_TRACE(tokens);
    const auto input = test::BackendInput<TypeParam>(static_cast<size_t>(tokens) * kHidden, 17);
    std::vector<int32_t> expert_ids(static_cast<size_t>(tokens) * kTopK);
    std::vector<float> expert_weights(static_cast<size_t>(tokens) * kTopK);
    for (int32_t t = 0; t < tokens; ++t) {
      expert_ids[t * kTopK] = t % kExperts;
      expert_ids[t * kTopK + 1] = (t + 1) % kExperts;
      expert_weights[t * kTopK] = 0.65F;
      expert_weights[t * kTopK + 1] = 0.35F;
    }

    std::vector<float> expected(static_cast<size_t>(tokens) * kHidden, 0.0F);
    for (int32_t t = 0; t < tokens; ++t) {
      for (int32_t k = 0; k < kTopK; ++k) {
        const int32_t e = expert_ids[t * kTopK + k];
        const float rw = expert_weights[t * kTopK + k];
        std::vector<float> inter(kInter, 0.0F);
        for (int32_t r = 0; r < kInter; ++r) {
          float g_sum = 0.0F;
          float u_sum = 0.0F;
          for (int32_t b = 0; b < kHidden / 128; ++b) {
            const float gs = gate_s[(e * (kInter / 128) + r / 128) * (kHidden / 128) + b];
            const float us = up_s[(e * (kInter / 128) + r / 128) * (kHidden / 128) + b];
            float g_dot = 0.0F;
            float u_dot = 0.0F;
            for (int32_t j = 0; j < 128; ++j) {
              const int32_t c = b * 128 + j;
              const float x = test::BackendFloat(input[t * kHidden + c]);
              g_dot += x * DecodeFp8Host(gate_w[(e * kInter + r) * kHidden + c]);
              u_dot += x * DecodeFp8Host(up_w[(e * kInter + r) * kHidden + c]);
            }
            g_sum += g_dot * gs;
            u_sum += u_dot * us;
          }
          inter[r] = (g_sum / (1.0F + std::exp(-g_sum))) * u_sum;
        }
        for (int32_t o = 0; o < kHidden; ++o) {
          float d_sum = 0.0F;
          for (int32_t b = 0; b < kInter / 128; ++b) {
            const float ds = down_s[(e * (kHidden / 128) + o / 128) * (kInter / 128) + b];
            float d_dot = 0.0F;
            for (int32_t j = 0; j < 128; ++j) {
              const int32_t c = b * 128 + j;
              d_dot += inter[c] * DecodeFp8Host(down_w[(e * kHidden + o) * kInter + c]);
            }
            d_sum += d_dot * ds;
          }
          expected[t * kHidden + o] += rw * d_sum;
        }
      }
    }

    // FP8 Tensor Core path (M >= 64) uses dynamic E4M3 activation quantization (~5% rel tolerance).
    const test::BackendTolerance base_tol = test::BackendMathTolerance<TypeParam>();
    const test::BackendTolerance tol =
        tokens >= 64 ? test::BackendTolerance{.absolute = 0.08F, .relative = 0.12F}
                     : test::BackendTolerance{.absolute = base_tol.absolute * 4.0F,
                                              .relative = base_tol.relative * 4.0F};
    for (size_t device = 0U; device < this->devices().size(); ++device) {
      SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
      test::BackendTensor<TypeParam> in_buf;
      test::BackendTensor<int32_t> ids_buf;
      test::BackendTensor<float> w_buf;
      test::BackendTensor<uint8_t> gw_buf;
      test::BackendTensor<float> gs_buf;
      test::BackendTensor<uint8_t> uw_buf;
      test::BackendTensor<float> us_buf;
      test::BackendTensor<uint8_t> dw_buf;
      test::BackendTensor<float> ds_buf;
      test::BackendTensor<float> inter_buf;
      test::BackendTensor<TypeParam> out_buf;
      ASSERT_TRUE(in_buf.Initialize(this->devices()[device], input));
      ASSERT_TRUE(ids_buf.Initialize(this->devices()[device], expert_ids));
      ASSERT_TRUE(w_buf.Initialize(this->devices()[device], expert_weights));
      ASSERT_TRUE(gw_buf.Initialize(this->devices()[device], gate_w));
      ASSERT_TRUE(gs_buf.Initialize(this->devices()[device], gate_s));
      ASSERT_TRUE(uw_buf.Initialize(this->devices()[device], up_w));
      ASSERT_TRUE(us_buf.Initialize(this->devices()[device], up_s));
      ASSERT_TRUE(dw_buf.Initialize(this->devices()[device], down_w));
      ASSERT_TRUE(ds_buf.Initialize(this->devices()[device], down_s));
      ASSERT_TRUE(inter_buf.Initialize(
          this->devices()[device],
          std::vector<float>(static_cast<size_t>(tokens) * kTopK * kInter, 0.0F)));
      ASSERT_TRUE(out_buf.Initialize(
          this->devices()[device],
          std::vector<TypeParam>(static_cast<size_t>(tokens) * kHidden)));

      ASSERT_TRUE(this->devices()[device]->Compute(
          test::BackendType<TypeParam>(),
          backend::MoeFp8Ffn{.input = in_buf.view(),
                             .expert_ids = ids_buf.view(),
                             .expert_weights = w_buf.view(),
                             .gate_weight = gw_buf.view(),
                             .gate_scales = gs_buf.view(),
                             .up_weight = uw_buf.view(),
                             .up_scales = us_buf.view(),
                             .down_weight = dw_buf.view(),
                             .down_scales = ds_buf.view(),
                             .intermediate = inter_buf.view(),
                             .token_count = tokens,
                             .expert_count = kExperts,
                             .top_k = kTopK,
                             .hidden_size = kHidden,
                             .intermediate_size = kInter,
                             .output = out_buf.view()}));
      std::vector<float> actual;
      ASSERT_TRUE(out_buf.ReadFloats(&actual));
      test::ExpectBackendClose(actual, expected, tol);
    }
  }
}

TYPED_TEST(MoeFp8BackendTest, VerifyMatchesSingleTokenBitExactAtQwen4Scale) {
  if constexpr (!std::is_same_v<TypeParam, backend::BFloat16>) {
    return;
  }
  constexpr int32_t kTokens = 8;
  constexpr int32_t kExperts = 64;
  constexpr int32_t kTopK = 8;
  constexpr int32_t kHidden = 2048;
  constexpr int32_t kInter = 512;

  const size_t gu_size = static_cast<size_t>(kExperts) * kInter * kHidden;
  const size_t gu_scales_size = static_cast<size_t>(kExperts) * (kInter / 128) * (kHidden / 128);
  const size_t dn_size = static_cast<size_t>(kExperts) * kHidden * kInter;
  const size_t dn_scales_size = static_cast<size_t>(kExperts) * (kHidden / 128) * (kInter / 128);

  std::vector<uint8_t> gate_w(gu_size);
  std::vector<uint8_t> up_w(gu_size);
  std::vector<uint8_t> down_w(dn_size);
  for (size_t i = 0U; i < gu_size; ++i) {
    gate_w[i] = MakeSmallFp8Code(static_cast<int32_t>(i * 7U + 3U));
    up_w[i] = MakeSmallFp8Code(static_cast<int32_t>(i * 11U + 5U));
  }
  for (size_t i = 0U; i < dn_size; ++i) {
    down_w[i] = MakeSmallFp8Code(static_cast<int32_t>(i * 13U + 1U));
  }
  std::vector<float> gate_s(gu_scales_size, 0.025F);
  std::vector<float> up_s(gu_scales_size, 0.020F);
  std::vector<float> down_s(dn_scales_size, 0.022F);
  const auto input = test::BackendInput<TypeParam>(static_cast<size_t>(kTokens) * kHidden, 23);

  // Test both unique_count == 64 (worst-case sentinel) and overlapping experts.
  std::vector<std::vector<int32_t>> id_patterns(2, std::vector<int32_t>(kTokens * kTopK));
  for (int32_t t = 0; t < kTokens; ++t) {
    for (int32_t k = 0; k < kTopK; ++k) {
      id_patterns[0][t * kTopK + k] = t * kTopK + k;
      id_patterns[1][t * kTopK + k] = (k == 0) ? 5 : ((t / 2 + k * 5) % kExperts);
    }
  }
  std::vector<float> expert_weights(kTokens * kTopK);
  for (int32_t i = 0; i < kTokens * kTopK; ++i) {
    expert_weights[i] = 0.06F + 0.015F * static_cast<float>(i % kTopK);
  }

  for (size_t device = 0U; device < this->devices().size(); ++device) {
    if (this->devices()[device]->kind() != backend::BackendKind::kCuda) {
      continue;
    }
    auto make_buf = [&](const auto &vec) {
      return memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], vec);
    };
    auto in_buf = make_buf(input);
    auto w_buf = make_buf(expert_weights);
    auto gw_buf = make_buf(gate_w);
    auto gs_buf = make_buf(gate_s);
    auto uw_buf = make_buf(up_w);
    auto us_buf = make_buf(up_s);
    auto dw_buf = make_buf(down_w);
    auto ds_buf = make_buf(down_s);
    auto inter_buf = make_buf(std::vector<float>(kTokens * kTopK * kInter, 0.0F));
    auto out_verify_buf = make_buf(std::vector<TypeParam>(kTokens * kHidden));
    ASSERT_TRUE(in_buf && w_buf && gw_buf && gs_buf && uw_buf && us_buf && dw_buf && ds_buf &&
                inter_buf && out_verify_buf);

    for (const auto &expert_ids : id_patterns) {
      auto ids_buf = make_buf(expert_ids);
      ASSERT_TRUE(ids_buf != nullptr);
      ASSERT_TRUE(this->devices()[device]->Compute(
          test::BackendType<TypeParam>(),
          backend::MoeFp8Ffn{.input = in_buf->view(),
                             .expert_ids = ids_buf->view(),
                             .expert_weights = w_buf->view(),
                             .gate_weight = gw_buf->view(),
                             .gate_scales = gs_buf->view(),
                             .up_weight = uw_buf->view(),
                             .up_scales = us_buf->view(),
                             .down_weight = dw_buf->view(),
                             .down_scales = ds_buf->view(),
                             .intermediate = inter_buf->view(),
                             .token_count = kTokens,
                             .expert_count = kExperts,
                             .top_k = kTopK,
                             .hidden_size = kHidden,
                             .intermediate_size = kInter,
                             .output = out_verify_buf->view()}));
      std::vector<TypeParam> verify_raw(kTokens * kHidden);
      ASSERT_TRUE(
          out_verify_buf->CopyToHost(verify_raw.size() * sizeof(TypeParam), verify_raw.data()));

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
            backend::MoeFp8Ffn{.input = in1_buf->view(),
                               .expert_ids = ids1_buf->view(),
                               .expert_weights = w1_buf->view(),
                               .gate_weight = gw_buf->view(),
                               .gate_scales = gs_buf->view(),
                               .up_weight = uw_buf->view(),
                               .up_scales = us_buf->view(),
                               .down_weight = dw_buf->view(),
                               .down_scales = ds_buf->view(),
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
          EXPECT_EQ(test::BackendFloat(verify_raw[t * kHidden + d]), test::BackendFloat(row_raw[d]))
              << "Bitwise mismatch at token=" << t << " col=" << d;
        }
      }
    }
  }
}

TEST(MoeFp8ValidationTest, RejectsInvalidArguments) {
  backend::OpenCLInvocation call;
  backend::MoeFp8Ffn op{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::MoeFp8Ffn>::Make(op, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::MoeFp8Ffn>::Make(op, nullptr));
  op.token_count = 1;
  op.expert_count = 2;
  op.top_k = 1;
  op.hidden_size = 64; // Must be divisible by 128.
  op.intermediate_size = 128;
  EXPECT_FALSE(runtime::OpenCLOperator<backend::MoeFp8Ffn>::Make(op, &call));
}

} // namespace
} // namespace backend_runtime_test
} // namespace kernels
} // namespace omni_runtime

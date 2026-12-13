#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/linear/fp8_channel_kernel/fp8_channel_cuda_runtime.h"
#include "kernels/ops/linear/fp8_channel_kernel/fp8_channel_opencl_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace backend_runtime_test {
namespace {

float DecodeFp8ChannelHost(const uint8_t code) {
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

uint8_t MakeChannelFp8Code(const int32_t seed) {
  const uint32_t sign = (static_cast<uint32_t>(seed) & 1U) << 7U;
  const uint32_t exp = 4U + (static_cast<uint32_t>(seed >> 1) % 5U);
  const uint32_t man = static_cast<uint32_t>(seed >> 4) & 7U;
  return static_cast<uint8_t>(sign | (exp << 3U) | man);
}

template <typename T> class Fp8ChannelBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(Fp8ChannelBackendTest, test::BackendTypes);

TYPED_TEST(Fp8ChannelBackendTest, MatchesReferenceAcrossGemvAndTensorGemmRegimes) {
  constexpr int32_t kInner = 256;
  constexpr int32_t kColumns = 128;

  std::vector<uint8_t> weight(static_cast<size_t>(kColumns) * kInner);
  for (size_t i = 0U; i < weight.size(); ++i) {
    weight[i] = MakeChannelFp8Code(static_cast<int32_t>(i * 9U + 7U));
  }
  std::vector<float> scales(static_cast<size_t>(kColumns));
  for (int32_t c = 0; c < kColumns; ++c) {
    scales[c] = 0.015F + 0.002F * static_cast<float>(c % 7);
  }

  for (const int32_t rows : {1, 8, 24}) {
    SCOPED_TRACE(rows);
    const auto input = test::BackendInput<TypeParam>(static_cast<size_t>(rows) * kInner, 13);
    std::vector<float> expected(static_cast<size_t>(rows) * kColumns, 0.0F);
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t c = 0; c < kColumns; ++c) {
        float acc = 0.0F;
        for (int32_t k = 0; k < kInner; ++k) {
          acc += test::BackendFloat(input[r * kInner + k]) *
                 DecodeFp8ChannelHost(weight[c * kInner + k]);
        }
        expected[r * kColumns + c] = acc * scales[c];
      }
    }

    const test::BackendTolerance base_tol = test::BackendMathTolerance<TypeParam>();
    const test::BackendTolerance tol =
        rows > 8 ? test::BackendTolerance{.absolute = 0.08F, .relative = 0.12F}
                 : test::BackendTolerance{.absolute = base_tol.absolute * 4.0F,
                                          .relative = base_tol.relative * 4.0F};
    for (size_t device = 0U; device < this->devices().size(); ++device) {
      SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
      test::BackendTensor<TypeParam> in_buf;
      test::BackendTensor<uint8_t> w_buf;
      test::BackendTensor<float> s_buf;
      test::BackendTensor<TypeParam> out_buf;
      ASSERT_TRUE(in_buf.Initialize(this->devices()[device], input));
      ASSERT_TRUE(w_buf.Initialize(this->devices()[device], weight));
      ASSERT_TRUE(s_buf.Initialize(this->devices()[device], scales));
      ASSERT_TRUE(out_buf.Initialize(
          this->devices()[device],
          std::vector<TypeParam>(static_cast<size_t>(rows) * kColumns)));

      ASSERT_TRUE(this->devices()[device]->Compute(
          test::BackendType<TypeParam>(),
          backend::Fp8ChannelLinear{.input = in_buf.view(),
                                    .weight = w_buf.view(),
                                    .weight_scales = s_buf.view(),
                                    .rows = rows,
                                    .inner = kInner,
                                    .columns = kColumns,
                                    .output = out_buf.view()}));
      std::vector<float> actual;
      ASSERT_TRUE(out_buf.ReadFloats(&actual));
      test::ExpectBackendClose(actual, expected, tol);
    }
  }
}

TEST(Fp8ChannelValidationTest, RejectsInvalidArguments) {
  backend::OpenCLInvocation call;
  backend::Fp8ChannelLinear op{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::Fp8ChannelLinear>::Make(op, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::Fp8ChannelLinear>::Make(op, nullptr));
}

} // namespace
} // namespace backend_runtime_test
} // namespace kernels
} // namespace omni_runtime

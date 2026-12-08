#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/speculative/dflash2_kernel/dflash2_cuda_runtime.h"
#include "kernels/ops/speculative/dflash2_kernel/dflash2_opencl_runtime.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class DFlash2BackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(DFlash2BackendTest, test::BackendTypes);

TYPED_TEST(DFlash2BackendTest, GroupedConvMatchesReference) {
  constexpr int32_t kBlock = 8;
  constexpr int32_t kHidden = 64;
  constexpr int32_t kGroup = 16;
  constexpr int32_t kTaps = 2;
  constexpr int32_t kNumGroups = kHidden / kGroup;

  const auto input = test::BackendInput<TypeParam>(kBlock * kHidden, 3);
  const auto coeff = test::BackendInput<TypeParam>(kBlock * 2 * kTaps * kNumGroups, 5);
  std::vector<float> base(2 * kTaps * kHidden, 0.0F);
  for (int32_t s = 0; s < 2; ++s) {
    for (int32_t d = 0; d < kHidden; ++d) {
      base[(s * kTaps + 0) * kHidden + d] = 1.0F;
      base[(s * kTaps + 1) * kHidden + d] = 0.05F;
    }
  }

  for (const int32_t side : {0, 1}) {
    std::vector<float> expected(kBlock * kHidden, 0.0F);
    for (int32_t t = 0; t < kBlock; ++t) {
      for (int32_t d = 0; d < kHidden; ++d) {
        const int32_t g = d / kGroup;
        float acc = 0.0F;
        for (int32_t tap = 0; tap < kTaps; ++tap) {
          if (t < tap) {
            break;
          }
          const float w = base[(side * kTaps + tap) * kHidden + d] +
                          test::BackendFloat(coeff[((t * 2 + side) * kTaps + tap) * kNumGroups + g]);
          acc += w * test::BackendFloat(input[(t - tap) * kHidden + d]);
        }
        expected[t * kHidden + d] = test::BackendRound<TypeParam>(acc);
      }
    }

    for (size_t device = 0U; device < this->devices().size(); ++device) {
      test::BackendTensor<TypeParam> in_buf;
      test::BackendTensor<TypeParam> coeff_buf;
      test::BackendTensor<float> base_buf;
      test::BackendTensor<TypeParam> out_buf;
      ASSERT_TRUE(in_buf.Initialize(this->devices()[device], input));
      ASSERT_TRUE(coeff_buf.Initialize(this->devices()[device], coeff));
      ASSERT_TRUE(base_buf.Initialize(this->devices()[device], base));
      ASSERT_TRUE(out_buf.Initialize(this->devices()[device],
                                     std::vector<TypeParam>(kBlock * kHidden)));
      ASSERT_TRUE(this->devices()[device]->Compute(
          test::BackendType<TypeParam>(),
          backend::DFlashGroupedConv{.input = in_buf.view(),
                                     .coeff = coeff_buf.view(),
                                     .base_kernel = base_buf.view(),
                                     .block_size = kBlock,
                                     .hidden_size = kHidden,
                                     .group_size = kGroup,
                                     .taps = kTaps,
                                     .side = side,
                                     .output = out_buf.view()}));
      std::vector<float> actual;
      ASSERT_TRUE(out_buf.ReadFloats(&actual));
      test::ExpectBackendClose(actual, expected, test::BackendMathTolerance<TypeParam>());
    }
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

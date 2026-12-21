#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/kernel_test_utils.h"
#include "kernels/ops/elementwise/fourier_action_embed_kernel/fourier_action_embed_cuda_runtime.h"
#include "kernels/ops/elementwise/fourier_action_embed_kernel/fourier_action_embed_opencl_runtime.h"

namespace omni_runtime::kernels {
namespace {

constexpr int32_t kWaypoints = 64;
constexpr int32_t kActionDim = 2;
constexpr int32_t kFourierFeats = 20;
constexpr float kMaxFreq = 100.0F;
constexpr float kTimestep = 0.3F;

std::vector<float> ComputeReference(const std::vector<float> &action, const float timestep,
                                    const int32_t num_waypoints, const int32_t action_dim,
                                    const int32_t num_fourier_feats, const float max_freq) {
  constexpr double kTwoPi = 6.28318530717958647692;
  constexpr double kSqrt2 = 1.41421356237309504880;
  const int32_t half = num_fourier_feats / 2;
  const int32_t channels = action_dim + 1;
  const int32_t out_stride = channels * num_fourier_feats;
  std::vector<float> output(static_cast<size_t>(num_waypoints) * out_stride, 0.0F);
  for (int32_t w = 0; w < num_waypoints; ++w) {
    for (int32_t c = 0; c < channels; ++c) {
      const double value =
          c < action_dim ? static_cast<double>(action[static_cast<size_t>(w) * action_dim + c])
                         : static_cast<double>(timestep);
      for (int32_t k = 0; k < half; ++k) {
        const double freq =
            half > 1 ? std::pow(10.0, std::log10(static_cast<double>(max_freq)) * k / (half - 1))
                     : 1.0;
        const double angle = value * freq * kTwoPi;
        const size_t base = static_cast<size_t>(w) * out_stride + c * num_fourier_feats;
        output[base + k] = static_cast<float>(std::sin(angle) * kSqrt2);
        output[base + half + k] = static_cast<float>(std::cos(angle) * kSqrt2);
      }
    }
  }
  return output;
}

class FourierActionEmbedKernelTest : public test::KernelTestFixture {};

TEST_F(FourierActionEmbedKernelTest, EncodesAlpamayoWaypointsAndTimestep) {
  std::vector<float> action(kWaypoints * kActionDim);
  for (int32_t i = 0; i < kWaypoints * kActionDim; ++i) {
    action[i] = 0.015F * static_cast<float>(i - kWaypoints);
  }
  const std::vector<float> expected =
      ComputeReference(action, kTimestep, kWaypoints, kActionDim, kFourierFeats, kMaxFreq);
  const auto action_device = memory::Buffer::CreateDeviceBufferFromVector(backend(), action);
  const auto output_device = memory::Buffer::CreateDeviceBuffer<float>(backend(), expected.size());
  ASSERT_TRUE((runtime::FourierActionEmbedKernelRuntime<float>::CompileAndLaunch(
      "fourier_action_embed_float", {.options = {.grid_dim = dim3(8, 1, 1),
                                                 .block_dim = dim3(256, 1, 1),
                                                 .shared_memory_bytes = 0},
                                     .action = action_device->device_address(),
                                     .timestep = kTimestep,
                                     .num_waypoints = kWaypoints,
                                     .action_dim = kActionDim,
                                     .num_fourier_feats = kFourierFeats,
                                     .max_freq = kMaxFreq,
                                     .output = output_device->device_address()})));
  ASSERT_TRUE(Sync());
  std::vector<float> actual(expected.size());
  ASSERT_TRUE(output_device->CopyDataToVector(&actual));
  EXPECT_TRUE(test::IsClose(actual, expected, 5.0e-4F));
}

} // namespace
} // namespace omni_runtime::kernels

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class FourierActionEmbedBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(FourierActionEmbedBackendTest, test::BackendTypes);

TYPED_TEST(FourierActionEmbedBackendTest, MatchesReferenceAcrossCudaAndOpenCL) {
  constexpr int32_t kTestWaypoints = 16;
  constexpr int32_t kTestActionDim = 2;
  constexpr int32_t kTestFeats = 20;
  constexpr float kTestMaxFreq = 100.0F;
  constexpr float kTestTime = 0.4F;
  const auto action = test::BackendInput<TypeParam>(kTestWaypoints * kTestActionDim, 11);
  std::vector<float> action_f32(action.size());
  std::vector<TypeParam> scaled_action(action.size());
  for (size_t i = 0U; i < action.size(); ++i) {
    scaled_action[i] = test::BackendValue<TypeParam>(test::BackendFloat(action[i]) * 0.25F);
    action_f32[i] = test::BackendFloat(scaled_action[i]);
  }
  const std::vector<float> expected_f32 = ComputeReference(
      action_f32, kTestTime, kTestWaypoints, kTestActionDim, kTestFeats, kTestMaxFreq);
  std::vector<float> expected(expected_f32.size());
  for (size_t i = 0U; i < expected.size(); ++i) {
    expected[i] = test::BackendRound<TypeParam>(expected_f32[i]);
  }
  const auto base_tol = test::BackendMathTolerance<TypeParam>();
  const test::BackendTolerance tol{std::max(base_tol.absolute, 5.0e-3F),
                                   std::max(base_tol.relative, 5.0e-3F)};
  std::array<std::vector<float>, 2U> results;
  for (size_t device = 0U; device < this->devices().size(); ++device) {
    SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
    test::BackendTensor<TypeParam> x;
    test::BackendTensor<TypeParam> y;
    ASSERT_TRUE(x.Initialize(this->devices()[device], scaled_action));
    ASSERT_TRUE(
        y.Initialize(this->devices()[device], std::vector<TypeParam>(expected.size())));
    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::FourierActionEmbed{.action = x.view(),
                                    .timestep = kTestTime,
                                    .num_waypoints = kTestWaypoints,
                                    .action_dim = kTestActionDim,
                                    .num_fourier_feats = kTestFeats,
                                    .max_freq = kTestMaxFreq,
                                    .output = y.view()}));
    ASSERT_TRUE(y.ReadFloats(&results[device]));
    test::ExpectBackendClose(results[device], expected, tol);
  }
  test::ExpectBackendClose(results[0], results[1], tol);
}

TEST(FourierActionEmbedValidationTest, RejectsInvalidArguments) {
  backend::OpenCLInvocation call;
  backend::FourierActionEmbed operation{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::FourierActionEmbed>::Make(operation, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::FourierActionEmbed>::Make(operation, nullptr));
  operation.num_waypoints = 4;
  operation.action_dim = 2;
  operation.num_fourier_feats = 19;
  operation.max_freq = 100.0F;
  EXPECT_FALSE(runtime::OpenCLOperator<backend::FourierActionEmbed>::Make(operation, &call));
  operation.num_fourier_feats = 20;
  operation.timestep = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(runtime::OpenCLOperator<backend::FourierActionEmbed>::Make(operation, &call));
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

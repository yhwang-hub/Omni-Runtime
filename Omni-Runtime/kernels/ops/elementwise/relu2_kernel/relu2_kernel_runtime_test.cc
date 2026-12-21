#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/kernel_test_utils.h"
#include "kernels/ops/elementwise/relu2_kernel/relu2_cuda_runtime.h"
#include "kernels/ops/elementwise/relu2_kernel/relu2_opencl_runtime.h"

namespace omni_runtime::kernels {
namespace {

class Relu2KernelTest : public test::KernelTestFixture {};

TEST_F(Relu2KernelTest, ComputesSquaredReluWithVectorizedAndTailElements) {
  constexpr uint64_t kElementCount = 9221U;
  std::vector<float> input(kElementCount);
  std::vector<float> expected(kElementCount);
  for (uint64_t i = 0U; i < kElementCount; ++i) {
    const float value = 0.01f * static_cast<float>(static_cast<int64_t>(i % 401U) - 200);
    input[i] = value;
    const float positive = value > 0.0f ? value : 0.0f;
    expected[i] = positive * positive;
  }
  const auto input_device = memory::Buffer::CreateDeviceBufferFromVector(backend(), input);
  const auto output_device = memory::Buffer::CreateDeviceBuffer<float>(backend(), expected.size());
  ASSERT_TRUE((runtime::Relu2KernelRuntime<float>::CompileAndLaunch(
      "relu2_float", {.options = {.grid_dim = dim3(32, 1, 1),
                                  .block_dim = dim3(256, 1, 1),
                                  .shared_memory_bytes = 0},
                      .input = input_device->device_address(),
                      .element_count = kElementCount,
                      .output = output_device->device_address()})));
  ASSERT_TRUE(Sync());
  std::vector<float> actual(expected.size());
  ASSERT_TRUE(output_device->CopyDataToVector(&actual));
  EXPECT_TRUE(test::IsClose(actual, expected, 1.0e-5f));
}

} // namespace
} // namespace omni_runtime::kernels

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class Relu2BackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(Relu2BackendTest, test::BackendTypes);

TYPED_TEST(Relu2BackendTest, MatchesReferenceAcrossOutOfPlaceAndInPlace) {
  for (const uint64_t count : {uint64_t(13U), uint64_t(9216U), uint64_t(9223U)}) {
    const auto input = test::BackendInput<TypeParam>(static_cast<size_t>(count), 7);
    std::vector<float> expected(static_cast<size_t>(count));
    for (size_t i = 0U; i < expected.size(); ++i) {
      const float value = test::BackendFloat(input[i]);
      const float positive = value > 0.0F ? value : 0.0F;
      expected[i] = test::BackendRound<TypeParam>(positive * positive);
    }
    for (const bool is_in_place : {false, true}) {
      std::array<std::vector<float>, 2U> results;
      for (size_t device = 0U; device < this->devices().size(); ++device) {
        SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
        SCOPED_TRACE(count);
        SCOPED_TRACE(is_in_place);
        test::BackendTensor<TypeParam> x;
        test::BackendTensor<TypeParam> y;
        ASSERT_TRUE(x.Initialize(this->devices()[device], input));
        ASSERT_TRUE(
            y.Initialize(this->devices()[device], std::vector<TypeParam>(input.size())));
        auto &output = is_in_place ? x : y;
        ASSERT_TRUE(this->devices()[device]->Compute(
            test::BackendType<TypeParam>(),
            backend::Relu2{
                .input = x.view(), .element_count = count, .output = output.view()}));
        ASSERT_TRUE(output.ReadFloats(&results[device]));
        test::ExpectBackendClose(results[device], expected,
                                 test::BackendMathTolerance<TypeParam>());
      }
      test::ExpectBackendClose(results[0], results[1], test::BackendMathTolerance<TypeParam>());
    }
  }
}

TEST(Relu2ValidationTest, RejectsInvalidArguments) {
  backend::OpenCLInvocation call;
  backend::Relu2 operation{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::Relu2>::Make(operation, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::Relu2>::Make(operation, nullptr));
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/kernel_test_utils.h"
#include "kernels/ops/elementwise/geglu_kernel/geglu_cuda_runtime.h"
#include "kernels/ops/elementwise/geglu_kernel/geglu_opencl_runtime.h"

namespace omni_runtime::kernels {
namespace {

float ReferenceGeluTanh(const float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCubicCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCubicCoeff * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

class GeGLUKernelTest : public test::KernelTestFixture {};

TEST_F(GeGLUKernelTest, ComputesGegluWithVectorizedAndTailElements) {
  constexpr uint64_t kElementCount = 16389U;
  std::vector<float> gate(kElementCount);
  std::vector<float> up(kElementCount);
  std::vector<float> expected(kElementCount);
  for (uint64_t i = 0U; i < kElementCount; ++i) {
    const float g = 0.01f * static_cast<float>(static_cast<int64_t>(i % 401U) - 200);
    const float u = 0.02f * static_cast<float>(static_cast<int64_t>((i * 7U) % 301U) - 150);
    gate[i] = g;
    up[i] = u;
    expected[i] = ReferenceGeluTanh(g) * u;
  }
  const auto gate_device = memory::Buffer::CreateDeviceBufferFromVector(backend(), gate);
  const auto up_device = memory::Buffer::CreateDeviceBufferFromVector(backend(), up);
  const auto output_device = memory::Buffer::CreateDeviceBuffer<float>(backend(), expected.size());
  ASSERT_TRUE((runtime::GeGLUKernelRuntime<float>::CompileAndLaunch(
      "geglu_float", {.options = {.grid_dim = dim3(32, 1, 1),
                                  .block_dim = dim3(256, 1, 1),
                                  .shared_memory_bytes = 0},
                      .gate = gate_device->device_address(),
                      .up = up_device->device_address(),
                      .element_count = kElementCount,
                      .output = output_device->device_address()})));
  ASSERT_TRUE(Sync());
  std::vector<float> actual(expected.size());
  ASSERT_TRUE(output_device->CopyDataToVector(&actual));
  EXPECT_TRUE(test::IsClose(actual, expected, 1.0e-4f));
}

} // namespace
} // namespace omni_runtime::kernels

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class GeGLUBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(GeGLUBackendTest, test::BackendTypes);

TYPED_TEST(GeGLUBackendTest, MatchesReferenceAcrossAlignedAndTailSizes) {
  for (const uint64_t count : {uint64_t(13U), uint64_t(4096U), uint64_t(16391U)}) {
    const auto gate = test::BackendInput<TypeParam>(static_cast<size_t>(count), 11);
    const auto up = test::BackendInput<TypeParam>(static_cast<size_t>(count), 23);
    std::vector<float> expected(static_cast<size_t>(count));
    for (size_t i = 0U; i < expected.size(); ++i) {
      const float g = test::BackendFloat(gate[i]);
      const float u = test::BackendFloat(up[i]);
      expected[i] = test::BackendRound<TypeParam>(kernels::ReferenceGeluTanh(g) * u);
    }
    std::array<std::vector<float>, 2U> results;
    for (size_t device = 0U; device < this->devices().size(); ++device) {
      SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
      SCOPED_TRACE(count);
      test::BackendTensor<TypeParam> g_t;
      test::BackendTensor<TypeParam> u_t;
      test::BackendTensor<TypeParam> y_t;
      ASSERT_TRUE(g_t.Initialize(this->devices()[device], gate));
      ASSERT_TRUE(u_t.Initialize(this->devices()[device], up));
      ASSERT_TRUE(y_t.Initialize(this->devices()[device], std::vector<TypeParam>(gate.size())));
      ASSERT_TRUE(this->devices()[device]->Compute(
          test::BackendType<TypeParam>(),
          backend::GeGLU{
              .gate = g_t.view(), .up = u_t.view(), .element_count = count, .output = y_t.view()}));
      ASSERT_TRUE(y_t.ReadFloats(&results[device]));
      test::ExpectBackendClose(results[device], expected,
                               test::BackendMathTolerance<TypeParam>());
    }
    test::ExpectBackendClose(results[0], results[1], test::BackendMathTolerance<TypeParam>());
  }
}

TEST(GeGLUValidationTest, RejectsInvalidArguments) {
  backend::OpenCLInvocation call;
  backend::GeGLU operation{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::GeGLU>::Make(operation, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::GeGLU>::Make(operation, nullptr));
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

#include <array>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/kernel_test_utils.h"
#include "kernels/ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_cuda_runtime.h"
#include "kernels/ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_opencl_runtime.h"

namespace omni_runtime::kernels {
namespace {

template <typename T>
std::vector<float> ComputeHwcPatchReference(const std::vector<uint8_t> &source,
                                            const int32_t width, const int32_t height,
                                            const int32_t patch_size, const int32_t merge_size) {
  std::vector<float> output(source.size(), 0.0F);
  const int32_t grid_w = width / patch_size;
  const int32_t merged_w = grid_w / merge_size;
  const int32_t local_area = merge_size * merge_size;
  const int32_t patch_area = patch_size * patch_size;
  for (int32_t row = 0; row < height; ++row) {
    for (int32_t col = 0; col < width; ++col) {
      const int32_t pr = row / patch_size;
      const int32_t pc = col / patch_size;
      const int32_t gr = pr / merge_size;
      const int32_t gc = pc / merge_size;
      const int32_t lr = pr % merge_size;
      const int32_t lc = pc % merge_size;
      const int32_t out_patch = (gr * merged_w + gc) * local_area + lr * merge_size + lc;
      const int32_t local_pixel = (row % patch_size) * patch_size + (col % patch_size);
      const size_t src = (static_cast<size_t>(row) * width + col) * 3U;
      const size_t dst = (static_cast<size_t>(out_patch) * patch_area + local_pixel) * 3U;
      for (int32_t c = 0; c < 3; ++c) {
        output[dst + c] =
            test::BackendRound<T>((static_cast<float>(source[src + c]) - 127.5F) / 127.5F);
      }
    }
  }
  return output;
}

class HwcPatchPreprocessKernelTest : public test::KernelTestFixture {};

TEST_F(HwcPatchPreprocessKernelTest, ConvertsRgbImageToBlockMajorHwcPatches) {
  constexpr int32_t kWidth = 64;
  constexpr int32_t kHeight = 32;
  constexpr int32_t kPatch = 16;
  constexpr int32_t kMerge = 2;
  std::vector<uint8_t> source(kWidth * kHeight * 3);
  for (size_t i = 0U; i < source.size(); ++i) {
    source[i] = static_cast<uint8_t>((i * 37U + 13U) & 255U);
  }
  const auto expected = ComputeHwcPatchReference<float>(source, kWidth, kHeight, kPatch, kMerge);
  const auto src_dev = memory::Buffer::CreateDeviceBufferFromVector(backend(), source);
  const auto dst_dev = memory::Buffer::CreateDeviceBuffer<float>(backend(), expected.size());
  ASSERT_TRUE((runtime::HwcPatchPreprocessKernelRuntime<float>::CompileAndLaunch(
      "hwc_patch_preprocess_float", {.options = {.grid_dim = dim3(8, 1, 1),
                                                 .block_dim = dim3(256, 1, 1),
                                                 .shared_memory_bytes = 0},
                                     .source = src_dev->device_address(),
                                     .width_pixels = kWidth,
                                     .height_pixels = kHeight,
                                     .patch_size = kPatch,
                                     .merge_size = kMerge,
                                     .destination = dst_dev->device_address()})));
  ASSERT_TRUE(Sync());
  std::vector<float> actual(expected.size());
  ASSERT_TRUE(dst_dev->CopyDataToVector(&actual));
  EXPECT_TRUE(test::IsClose(actual, expected, 1.0e-5F));
}

} // namespace
} // namespace omni_runtime::kernels

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class HwcPatchPreprocessBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(HwcPatchPreprocessBackendTest, test::BackendTypes);

TYPED_TEST(HwcPatchPreprocessBackendTest, MatchesReferenceAcrossBackends) {
  constexpr int32_t kWidth = 64;
  constexpr int32_t kHeight = 64;
  constexpr int32_t kPatch = 16;
  constexpr int32_t kMerge = 2;
  std::vector<uint8_t> source(kWidth * kHeight * 3);
  for (size_t i = 0U; i < source.size(); ++i) {
    source[i] = static_cast<uint8_t>((i * 53U + 7U) & 255U);
  }
  const auto expected =
      ComputeHwcPatchReference<TypeParam>(source, kWidth, kHeight, kPatch, kMerge);
  std::array<std::vector<float>, 2U> results;
  for (size_t device = 0U; device < this->devices().size(); ++device) {
    SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
    const auto src = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], source);
    test::BackendTensor<TypeParam> dst;
    ASSERT_NE(src, nullptr);
    ASSERT_TRUE(dst.Initialize(this->devices()[device], std::vector<TypeParam>(expected.size())));
    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::HwcPatchPreprocess{.source = src->view(),
                                    .width_pixels = kWidth,
                                    .height_pixels = kHeight,
                                    .patch_size = kPatch,
                                    .merge_size = kMerge,
                                    .destination = dst.view()}));
    ASSERT_TRUE(dst.ReadFloats(&results[device]));
    test::ExpectBackendClose(results[device], expected, test::BackendMathTolerance<TypeParam>());
  }
  test::ExpectBackendClose(results[0], results[1], test::BackendMathTolerance<TypeParam>());
}

TEST(HwcPatchPreprocessValidationTest, RejectsInvalidImageGeometry) {
  backend::OpenCLInvocation call;
  backend::HwcPatchPreprocess operation{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::HwcPatchPreprocess>::Make(operation, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::HwcPatchPreprocess>::Make(operation, nullptr));
  operation.width_pixels = 48;
  operation.height_pixels = 32;
  operation.patch_size = 16;
  operation.merge_size = 2;
  EXPECT_FALSE(runtime::OpenCLOperator<backend::HwcPatchPreprocess>::Make(operation, &call));
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

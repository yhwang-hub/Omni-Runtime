#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/kernel_test_utils.h"
#include "kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_cuda_runtime.h"
#include "kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_opencl_runtime.h"

namespace omni_runtime::kernels {
namespace {

std::vector<std::pair<int32_t, float>> ReferenceWeights(const int32_t out_index,
                                                        const int32_t in_size,
                                                        const int32_t out_size) {
  const float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
  const float inv_scale = scale >= 1.0F ? (1.0F / scale) : 1.0F;
  const float support = scale >= 1.0F ? scale : 1.0F;
  const float center = scale * (static_cast<float>(out_index) + 0.5F);
  const int32_t begin = std::max(static_cast<int32_t>(std::floor(center - support + 0.5F)), 0);
  const int32_t end = std::min(static_cast<int32_t>(std::floor(center + support + 0.5F)), in_size);
  std::vector<std::pair<int32_t, float>> weights;
  float sum = 0.0F;
  for (int32_t x = begin; x < end; ++x) {
    const float dist = std::fabs((static_cast<float>(x) - center + 0.5F) * inv_scale);
    const float w = std::max(0.0F, 1.0F - dist);
    weights.emplace_back(x, w);
    sum += w;
  }
  for (auto &entry : weights) {
    entry.second /= sum;
  }
  return weights;
}

template <typename T>
std::vector<float> ComputePosEmbedReference(const std::vector<T> &input,
                                            const std::vector<T> &pos_weight,
                                            const int32_t grid_height, const int32_t grid_width,
                                            const int32_t pos_grid_size, const int32_t hidden_size,
                                            const int32_t merge_size) {
  const int32_t total_patches = grid_height * grid_width;
  std::vector<float> output(static_cast<size_t>(total_patches) * hidden_size, 0.0F);
  const int32_t local_area = merge_size * merge_size;
  const int32_t merged_width = grid_width / merge_size;
  for (int32_t p = 0; p < total_patches; ++p) {
    const int32_t group = p / local_area;
    const int32_t local = p % local_area;
    const int32_t row = (group / merged_width) * merge_size + local / merge_size;
    const int32_t col = (group % merged_width) * merge_size + local % merge_size;
    const auto wy = ReferenceWeights(row, pos_grid_size, grid_height);
    const auto wx = ReferenceWeights(col, pos_grid_size, grid_width);
    for (int32_t d = 0; d < hidden_size; ++d) {
      float acc = 0.0F;
      for (const auto &[iy, yw] : wy) {
        for (const auto &[ix, xw] : wx) {
          const size_t src =
              (static_cast<size_t>(iy) * pos_grid_size + ix) * hidden_size + d;
          acc += yw * xw * test::BackendFloat(pos_weight[src]);
        }
      }
      const size_t dst = static_cast<size_t>(p) * hidden_size + d;
      output[dst] = test::BackendRound<T>(test::BackendFloat(input[dst]) +
                                          test::BackendRound<T>(acc));
    }
  }
  return output;
}

class AntialiasPositionEmbeddingKernelTest : public test::KernelTestFixture {};

TEST_F(AntialiasPositionEmbeddingKernelTest, InterpolatesUpsampleAndDownsampleGrids) {
  constexpr int32_t kPosGrid = 16;
  constexpr int32_t kGridH = 12;
  constexpr int32_t kGridW = 20;
  constexpr int32_t kHidden = 64;
  constexpr int32_t kMerge = 2;
  const auto input = test::BackendInput<float>(kGridH * kGridW * kHidden, 3);
  const auto pos = test::BackendInput<float>(kPosGrid * kPosGrid * kHidden, 7);
  const auto expected =
      ComputePosEmbedReference(input, pos, kGridH, kGridW, kPosGrid, kHidden, kMerge);
  const auto input_dev = memory::Buffer::CreateDeviceBufferFromVector(backend(), input);
  const auto pos_dev = memory::Buffer::CreateDeviceBufferFromVector(backend(), pos);
  const auto out_dev = memory::Buffer::CreateDeviceBuffer<float>(backend(), expected.size());
  ASSERT_TRUE((runtime::AntialiasPositionEmbeddingKernelRuntime<float>::CompileAndLaunch(
      "antialias_pos_embed_float", {.options = {.grid_dim = dim3(kGridH * kGridW, 1, 1),
                                                .block_dim = dim3(256, 1, 1),
                                                .shared_memory_bytes = 0},
                                    .input = input_dev->device_address(),
                                    .position_weight = pos_dev->device_address(),
                                    .grid_height = kGridH,
                                    .grid_width = kGridW,
                                    .position_grid_size = kPosGrid,
                                    .hidden_size = kHidden,
                                    .merge_size = kMerge,
                                    .output = out_dev->device_address()})));
  ASSERT_TRUE(Sync());
  std::vector<float> actual(expected.size());
  ASSERT_TRUE(out_dev->CopyDataToVector(&actual));
  EXPECT_TRUE(test::IsClose(actual, expected, 1.0e-5F));
}

} // namespace
} // namespace omni_runtime::kernels

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T>
class AntialiasPositionEmbeddingBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(AntialiasPositionEmbeddingBackendTest, test::BackendTypes);

TYPED_TEST(AntialiasPositionEmbeddingBackendTest, MatchesReferenceAcrossBackendsAndInPlace) {
  constexpr int32_t kPosGrid = 8;
  constexpr int32_t kGridH = 6;
  constexpr int32_t kGridW = 10;
  constexpr int32_t kHidden = 48;
  constexpr int32_t kMerge = 2;
  const auto input = test::BackendInput<TypeParam>(kGridH * kGridW * kHidden, 5);
  const auto pos = test::BackendInput<TypeParam>(kPosGrid * kPosGrid * kHidden, 9);
  const auto expected =
      ComputePosEmbedReference(input, pos, kGridH, kGridW, kPosGrid, kHidden, kMerge);
  for (const bool is_in_place : {false, true}) {
    std::array<std::vector<float>, 2U> results;
    for (size_t device = 0U; device < this->devices().size(); ++device) {
      SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
      SCOPED_TRACE(is_in_place);
      test::BackendTensor<TypeParam> x;
      test::BackendTensor<TypeParam> p;
      test::BackendTensor<TypeParam> y;
      ASSERT_TRUE(x.Initialize(this->devices()[device], input));
      ASSERT_TRUE(p.Initialize(this->devices()[device], pos));
      ASSERT_TRUE(y.Initialize(this->devices()[device], std::vector<TypeParam>(input.size())));
      auto &output = is_in_place ? x : y;
      ASSERT_TRUE(this->devices()[device]->Compute(
          test::BackendType<TypeParam>(),
          backend::AntialiasPositionEmbedding{.input = x.view(),
                                              .position_weight = p.view(),
                                              .grid_height = kGridH,
                                              .grid_width = kGridW,
                                              .position_grid_size = kPosGrid,
                                              .hidden_size = kHidden,
                                              .merge_size = kMerge,
                                              .output = output.view()}));
      ASSERT_TRUE(output.ReadFloats(&results[device]));
      test::ExpectBackendClose(results[device], expected,
                               test::BackendMathTolerance<TypeParam>());
    }
    test::ExpectBackendClose(results[0], results[1], test::BackendMathTolerance<TypeParam>());
  }
}

TEST(AntialiasPositionEmbeddingValidationTest, RejectsInvalidGrid) {
  backend::OpenCLInvocation call;
  backend::AntialiasPositionEmbedding operation{};
  EXPECT_FALSE(
      runtime::OpenCLOperator<backend::AntialiasPositionEmbedding>::Make(operation, &call));
  EXPECT_FALSE(
      runtime::OpenCLOperator<backend::AntialiasPositionEmbedding>::Make(operation, nullptr));
  operation.grid_height = 5;
  operation.grid_width = 6;
  operation.position_grid_size = 16;
  operation.hidden_size = 64;
  operation.merge_size = 2;
  EXPECT_FALSE(
      runtime::OpenCLOperator<backend::AntialiasPositionEmbedding>::Make(operation, &call));
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

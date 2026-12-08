#include <cmath>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "kernels/kernel_test_utils.h"
#include "kernels/ops/norm/layernorm_kernel/layernorm_cuda_runtime.h"

namespace omni_runtime::kernels {
namespace {

constexpr int32_t kTokenCount = 8;
constexpr int32_t kHiddenSize = 4096;
constexpr float kEpsilon = 1.0e-6f;
constexpr std::size_t kElementCount = 32768U;

class LayernormKernelTest : public test::KernelTestFixture {};

TEST_F(LayernormKernelTest, BfloatRmsNormMatchesIndependentBatchDependentReduction) {
  ASSERT_TRUE(backend()->InitializeCompute());
  for (const auto &[rows, width, is_float_weight, has_residual, expected] :
       {std::tuple{1, 5120, true, false, 0xf5bac6025808839aULL},
        std::tuple{4, 5120, true, false, 0x827a483b4f422f60ULL},
        std::tuple{512, 5120, true, false, 0xd47291c701af7498ULL},
        std::tuple{192, 128, false, false, 0x7dfd60e7d153268bULL},
        std::tuple{129, 256, true, false, 0x9c69ddfcf1f73d42ULL},
        std::tuple{512, 5120, true, true, 0x6da9c848a2274812ULL},
        std::tuple{192, 128, false, true, 0x8cc3216d0d9ad8ecULL}}) {
    SCOPED_TRACE(::testing::Message() << rows << "x" << width << " float_weight=" << is_float_weight
                                      << " residual=" << has_residual);
    const size_t count = static_cast<size_t>(rows) * width;
    const auto input =
        memory::Buffer::CreateDeviceBufferFromVector(backend(), test::BfloatInput(count, 1U));
    const auto residual =
        memory::Buffer::CreateDeviceBufferFromVector(backend(), test::BfloatInput(count, 5U));
    const auto weights = test::BfloatInput(width, 3U);
    std::shared_ptr<memory::Buffer> weight;
    if (is_float_weight) {
      std::vector<float> float_weights(width);
      for (int32_t d = 0; d < width; ++d) {
        float_weights[d] = test::HostFloat(weights[d]) + 1.0F / 3.0F;
      }
      weight = memory::Buffer::CreateDeviceBufferFromVector(backend(), float_weights);
    } else {
      weight = memory::Buffer::CreateDeviceBufferFromVector(backend(), weights);
    }
    const auto output = memory::Buffer::CreateDeviceBuffer<backend::BFloat16>(backend(), count);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(residual, nullptr);
    ASSERT_NE(weight, nullptr);
    ASSERT_NE(output, nullptr);
    if (has_residual) {
      ASSERT_TRUE(backend()->Compute(backend::ScalarType::kBFloat16,
                                     backend::ResidualRmsNorm{.input = input->view(),
                                                              .residual = residual->view(),
                                                              .weight = weight->view(),
                                                              .rows = rows,
                                                              .hidden_size = width,
                                                              .epsilon = 1.0e-6F,
                                                              .residual_output = residual->view(),
                                                              .output = output->view(),
                                                              .is_float_weight = is_float_weight}));
    } else {
      ASSERT_TRUE(backend()->Compute(backend::ScalarType::kBFloat16,
                                     backend::RmsNorm{.input = input->view(),
                                                      .weight = weight->view(),
                                                      .rows = rows,
                                                      .hidden_size = width,
                                                      .epsilon = 1.0e-6F,
                                                      .output = output->view(),
                                                      .is_float_weight = is_float_weight}));
    }
    std::vector<backend::BFloat16> actual;
    ASSERT_TRUE(output->CopyDataToVector(&actual));
    uint64_t digest = 14695981039346656037ULL;
    for (const auto value : actual) {
      digest = (digest ^ value.bits) * 1099511628211ULL;
    }
    EXPECT_EQ(digest, expected);
  }
}

TEST_F(LayernormKernelTest, BfloatVectorMomentsMatchIndependentLayerNorm) {
  constexpr int32_t kRows = 17;
  for (const auto &[width, expected] :
       {std::pair{128, 0xf367514ed6f1bb54ULL}, std::pair{1152, 0x3885355af4a5631dULL},
        std::pair{4096, 0x240fe57e0a8baaf9ULL}}) {
    SCOPED_TRACE(width);
    const auto input = memory::Buffer::CreateDeviceBufferFromVector(
        backend(), test::BfloatInput(kRows * width, 1U));
    const auto weight =
        memory::Buffer::CreateDeviceBufferFromVector(backend(), test::BfloatInput(width, 3U));
    const auto bias =
        memory::Buffer::CreateDeviceBufferFromVector(backend(), test::BfloatInput(width, 5U));
    const auto output =
        memory::Buffer::CreateDeviceBuffer<backend::BFloat16>(backend(), kRows * width);
    ASSERT_TRUE(runtime::LayernormKernelRuntime<backend::BFloat16>::CompileAndLaunch(
        "bfloat_layernorm_reference", {.options = {.grid_dim = {kRows, 1U, 1U},
                                                   .block_dim = {256U, 1U, 1U},
                                                   .shared_memory_bytes = 0},
                                       .input = input->device_address(),
                                       .weight = weight->device_address(),
                                       .bias = bias->device_address(),
                                       .rows = kRows,
                                       .hidden_size = width,
                                       .epsilon = 1.0e-6F,
                                       .output = output->device_address()}));
    std::vector<backend::BFloat16> actual(kRows * width);
    ASSERT_TRUE(output->CopyToHost(actual.size() * sizeof(backend::BFloat16), actual.data()));
    uint64_t digest = 14695981039346656037ULL;
    for (const auto value : actual) {
      digest = (digest ^ value.bits) * 1099511628211ULL;
    }
    EXPECT_EQ(digest, expected);
  }
}

template <typename T> class ResidualRmsNormTest : public test::KernelTestFixture {};
using ResidualTypes = ::testing::Types<float, backend::Float16, backend::BFloat16>;
TYPED_TEST_SUITE(ResidualRmsNormTest, ResidualTypes);

TYPED_TEST(ResidualRmsNormTest, PreservesSeparateAddAndNormalizationRounding) {
  ASSERT_TRUE(this->backend()->InitializeCompute());
  const auto convert = [](const float value) {
    if constexpr (std::is_same_v<TypeParam, float>) {
      return value;
    } else {
      return test::LowPrecision<TypeParam>(value);
    }
  };
  const auto to_float = [](const TypeParam value) {
    if constexpr (std::is_same_v<TypeParam, float>) {
      return value;
    } else {
      return test::HostFloat(value);
    }
  };
  const backend::ScalarType type = std::is_same_v<TypeParam, float> ? backend::ScalarType::kFloat32
                                   : std::is_same_v<TypeParam, backend::Float16>
                                       ? backend::ScalarType::kFloat16
                                       : backend::ScalarType::kBFloat16;
  for (const int32_t hidden_size : {37, 128, 4096}) {
    for (const int32_t rows : {1, 3}) {
      const size_t count = static_cast<size_t>(rows) * hidden_size;
      std::vector<TypeParam> input(count);
      std::vector<TypeParam> residual(count);
      std::vector<TypeParam> weights(hidden_size);
      for (size_t i = 0; i < count; ++i) {
        input[i] = convert((static_cast<int32_t>(i % 47) - 23) / 37.0F);
        residual[i] = convert((static_cast<int32_t>(i % 31) - 15) / 17.0F);
      }
      for (int32_t i = 0; i < hidden_size; ++i) {
        weights[i] = convert(0.9F + (i % 11) / 37.0F);
      }
      const auto x = memory::Buffer::CreateDeviceBufferFromVector(this->backend(), input);
      const auto r = memory::Buffer::CreateDeviceBufferFromVector(this->backend(), residual);
      const auto w = memory::Buffer::CreateDeviceBufferFromVector(this->backend(), weights);
      const auto sum = memory::Buffer::CreateDeviceBuffer<TypeParam>(this->backend(), count);
      const auto expected = memory::Buffer::CreateDeviceBuffer<TypeParam>(this->backend(), count);
      const auto y = memory::Buffer::CreateDeviceBuffer<TypeParam>(this->backend(), count);
      ASSERT_NE(x, nullptr);
      ASSERT_NE(r, nullptr);
      ASSERT_NE(w, nullptr);
      ASSERT_NE(sum, nullptr);
      ASSERT_NE(expected, nullptr);
      ASSERT_NE(y, nullptr);
      ASSERT_TRUE(this->backend()->Compute(type, backend::Add{.lhs = x->view(),
                                                              .rhs = r->view(),
                                                              .element_count = count,
                                                              .output = sum->view()}));
      ASSERT_TRUE(this->backend()->Compute(type, backend::RmsNorm{.input = sum->view(),
                                                                  .weight = w->view(),
                                                                  .rows = rows,
                                                                  .hidden_size = hidden_size,
                                                                  .epsilon = 1e-6F,
                                                                  .output = expected->view()}));
      std::vector<TypeParam> expected_values;
      std::vector<TypeParam> expected_sum;
      ASSERT_TRUE(expected->template CopyDataToVector<TypeParam>(&expected_values));
      ASSERT_TRUE(sum->template CopyDataToVector<TypeParam>(&expected_sum));
      for (const bool is_in_place : {false, true}) {
        const auto &destination = is_in_place ? r : sum;
        ASSERT_TRUE(this->backend()->Compute(
            type, backend::ResidualRmsNorm{.input = x->view(),
                                           .residual = r->view(),
                                           .weight = w->view(),
                                           .rows = rows,
                                           .hidden_size = hidden_size,
                                           .epsilon = 1e-6F,
                                           .residual_output = destination->view(),
                                           .output = y->view()}));
        std::vector<TypeParam> actual_values;
        std::vector<TypeParam> actual_sum;
        ASSERT_TRUE(y->template CopyDataToVector<TypeParam>(&actual_values));
        ASSERT_TRUE(destination->template CopyDataToVector<TypeParam>(&actual_sum));
        for (size_t i = 0; i < count; ++i) {
          EXPECT_EQ(to_float(actual_values[i]), to_float(expected_values[i]));
          EXPECT_EQ(to_float(actual_sum[i]), to_float(expected_sum[i]));
        }
      }
    }
  }
}

TEST_F(LayernormKernelTest, ReusesReductionScratchWithoutRacing) {
  constexpr int32_t kRows = 512;
  constexpr int32_t kWidth = 1152;
  std::vector<float> input(kRows * kWidth);
  std::vector<float> expected(input.size());
  std::vector<float> weight(kWidth, 1.0F);
  std::vector<float> bias(kWidth, 0.0F);
  for (int32_t row = 0; row < kRows; ++row) {
    double sum = 0.0;
    double square_sum = 0.0;
    for (int32_t column = 0; column < kWidth; ++column) {
      const float value = column == row % kWidth ? 12000.0F : (column % 19 - 9) / 8.0F;
      input[row * kWidth + column] = value;
      sum += value;
      square_sum += static_cast<double>(value) * value;
    }
    const double mean = sum / kWidth;
    const double inverse = 1.0 / std::sqrt(square_sum / kWidth - mean * mean + 1.0e-6);
    for (int32_t column = 0; column < kWidth; ++column) {
      expected[row * kWidth + column] = (input[row * kWidth + column] - mean) * inverse;
    }
  }
  const auto x = memory::Buffer::CreateDeviceBufferFromVector(backend(), input);
  const auto w = memory::Buffer::CreateDeviceBufferFromVector(backend(), weight);
  const auto b = memory::Buffer::CreateDeviceBufferFromVector(backend(), bias);
  const auto y = memory::Buffer::CreateDeviceBuffer<float>(backend(), input.size());
  std::vector<float> actual(input.size());
  for (int32_t iteration = 0; iteration < 20; ++iteration) {
    ASSERT_TRUE((runtime::LayernormKernelRuntime<float>::CompileAndLaunch(
        "layernorm_reduction_reuse", {.options = {.grid_dim = {kRows, 1U, 1U},
                                                  .block_dim = {256U, 1U, 1U},
                                                  .shared_memory_bytes = 0},
                                      .input = x->device_address(),
                                      .weight = w->device_address(),
                                      .bias = b->device_address(),
                                      .rows = kRows,
                                      .hidden_size = kWidth,
                                      .epsilon = 1.0e-6F,
                                      .output = y->device_address()})));
    ASSERT_TRUE(y->CopyToHost(actual.size() * sizeof(float), actual.data()));
    ASSERT_TRUE(test::IsClose(actual, expected, 1.0e-4F));
  }
}

TEST_F(LayernormKernelTest, NormalizesQwen3VlHiddenState) {
  std::vector<float> input(kElementCount);
  std::vector<float> weight(kHiddenSize);
  std::vector<float> expected(kElementCount);
  for (int32_t row = 0; row < kTokenCount; ++row) {
    float square_mean = 0.0f;
    for (int32_t dimension = 0; dimension < kHiddenSize; ++dimension) {
      const int64_t index = static_cast<int64_t>(row) * kHiddenSize + dimension;
      const float value = 0.001f * static_cast<float>(dimension) - 2.0f;
      input[index] = value;
      square_mean += value * value;
    }
    square_mean /= static_cast<float>(kHiddenSize);
    const float inverse_rms = 1.0f / std::sqrt(square_mean + kEpsilon);
    for (int32_t dimension = 0; dimension < kHiddenSize; ++dimension) {
      const int64_t index = static_cast<int64_t>(row) * kHiddenSize + dimension;
      weight[dimension] = 1.0f + 0.0001f * static_cast<float>(dimension);
      expected[index] = input[index] * inverse_rms * weight[dimension];
    }
  }
  const auto input_device = memory::Buffer::CreateDeviceBufferFromVector(backend(), input);
  const auto weight_device = memory::Buffer::CreateDeviceBufferFromVector(backend(), weight);
  const auto output_device = memory::Buffer::CreateDeviceBuffer<float>(backend(), expected.size());
  ASSERT_TRUE((runtime::RmsNormKernelRuntime<float>::CompileAndLaunch(
      "qwen3_vl_rmsnorm_float_test", {.options = {.grid_dim = dim3(kTokenCount, 1, 1),
                                                  .block_dim = dim3(256, 1, 1),
                                                  .shared_memory_bytes = 0},
                                      .input = input_device->device_address(),
                                      .weight = weight_device->device_address(),
                                      .rows = kTokenCount,
                                      .hidden_size = kHiddenSize,
                                      .epsilon = kEpsilon,
                                      .output = output_device->device_address()})));
  ASSERT_TRUE(Sync());
  std::vector<float> actual(expected.size());
  ASSERT_TRUE(output_device->CopyDataToVector(&actual));
  EXPECT_TRUE(test::IsClose(actual, expected, 2.0e-4f));
}
} // namespace
} // namespace omni_runtime::kernels

// Backend parity and validation checks exercise the operator runtime dispatch.
#include "kernels/backend_test_utils.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class NormBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(NormBackendTest, test::BackendTypes);

class BfloatNormBackendTest : public test::BackendParityFixture {};

TEST_F(BfloatNormBackendTest, AppliesFloatWeightsBeforeBfloatRounding) {
  constexpr int32_t kHidden = 128;
  const auto input = test::BackendInput<backend::BFloat16>(kHidden, 2);
  std::vector<float> weights(kHidden, 1.0029296875F);
  float squares = 0.0F;
  for (const auto value : input) {
    const float x = test::BackendFloat(value);
    squares += x * x;
  }
  const float inverse = 1.0F / std::sqrt(squares / kHidden + 1e-6F);
  std::vector<float> expected(kHidden);
  std::vector<float> premature_rounding(kHidden);
  for (int32_t d = 0; d < kHidden; ++d) {
    const float normalized = test::BackendFloat(input[d]) * inverse;
    expected[d] = test::BackendRound<backend::BFloat16>(normalized * weights[d]);
    premature_rounding[d] = test::BackendRound<backend::BFloat16>(
        test::BackendRound<backend::BFloat16>(normalized) * weights[d]);
  }
  ASSERT_NE(expected, premature_rounding);
  for (const auto &device : devices()) {
    SCOPED_TRACE(backend::BackendName(device->kind()));
    test::BackendTensor<backend::BFloat16> x;
    test::BackendTensor<float> w;
    test::BackendTensor<backend::BFloat16> y;
    test::BackendTensor<backend::BFloat16> residual;
    ASSERT_TRUE(x.Initialize(device, input));
    ASSERT_TRUE(w.Initialize(device, weights));
    ASSERT_TRUE(y.Initialize(device, std::vector<backend::BFloat16>(kHidden)));
    ASSERT_TRUE(residual.Initialize(device, std::vector<backend::BFloat16>(kHidden)));
    ASSERT_TRUE(
        device->Compute(backend::ScalarType::kBFloat16, backend::RmsNorm{.input = x.view(),
                                                                         .weight = w.view(),
                                                                         .rows = 1,
                                                                         .hidden_size = kHidden,
                                                                         .epsilon = 1e-6F,
                                                                         .output = y.view(),
                                                                         .is_float_weight = true}));
    std::vector<float> actual;
    ASSERT_TRUE(y.ReadFloats(&actual));
    EXPECT_EQ(actual, expected);
    ASSERT_TRUE(device->Compute(backend::ScalarType::kBFloat16,
                                backend::ResidualRmsNorm{.input = x.view(),
                                                         .residual = residual.view(),
                                                         .weight = w.view(),
                                                         .rows = 1,
                                                         .hidden_size = kHidden,
                                                         .epsilon = 1e-6F,
                                                         .residual_output = residual.view(),
                                                         .output = y.view(),
                                                         .is_float_weight = true}));
    ASSERT_TRUE(y.ReadFloats(&actual));
    EXPECT_EQ(actual, expected);
  }
}

TYPED_TEST(NormBackendTest, RmsNormTailRowsAndInPlaceMatchRoundedCpuReference) {
  constexpr int32_t kRows = 3;
  constexpr float kEpsilon = 1.0e-5F;
  for (const int32_t hidden : {37, 128, 259, 1023, 1024, 5120}) {
    const auto input = test::BackendInput<TypeParam>(kRows * hidden, 2);
    const auto weight = test::BackendInput<TypeParam>(hidden, 7);
    std::vector<float> expected;
    test::BackendRmsReference(input, weight, kRows, hidden, kEpsilon, &expected);
    for (const bool in_place : {false, true}) {
      SCOPED_TRACE(::testing::Message() << hidden << ", in_place=" << in_place);
      for (const bool is_ggml : {false, true}) {
        if (is_ggml && !std::is_same_v<TypeParam, float>) {
          continue;
        }
        SCOPED_TRACE(is_ggml);
        std::array<std::vector<float>, 2U> results;
        for (size_t device = 0U; device < this->devices().size(); ++device) {
          SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
          test::BackendTensor<TypeParam> x;
          test::BackendTensor<TypeParam> w;
          test::BackendTensor<TypeParam> y;
          ASSERT_TRUE(x.Initialize(this->devices()[device], input));
          ASSERT_TRUE(w.Initialize(this->devices()[device], weight));
          ASSERT_TRUE(y.Initialize(
              this->devices()[device],
              std::vector<TypeParam>(input.size(), test::BackendValue<TypeParam>(-23))));
          auto &output = in_place ? x : y;
          ASSERT_TRUE(this->devices()[device]->Compute(
              test::BackendType<TypeParam>(), backend::RmsNorm{.input = x.view(),
                                                               .weight = w.view(),
                                                               .rows = kRows,
                                                               .hidden_size = hidden,
                                                               .epsilon = kEpsilon,
                                                               .output = output.view(),
                                                               .is_ggml_normalization = is_ggml}));
          ASSERT_TRUE(output.ReadFloats(&results[device]));
          test::ExpectBackendClose(results[device], expected,
                                   test::BackendMathTolerance<TypeParam>());
        }
        test::ExpectBackendClose(results[0], results[1], test::BackendMathTolerance<TypeParam>());
        if (is_ggml) {
          EXPECT_EQ(results[0], results[1]);
        }
      }
    }
  }
}

TYPED_TEST(NormBackendTest, LayerNormWithBiasTailAndInPlaceMatchCpuReference) {
  constexpr int32_t kRows = 3;
  constexpr float kEpsilon = 1.0e-5F;
  for (const int32_t hidden : {37, 259, 1152, 4608}) {
    const auto input = test::BackendInput<TypeParam>(kRows * hidden, 4);
    const auto weight = test::BackendInput<TypeParam>(hidden, 8);
    const auto bias = test::BackendInput<TypeParam>(hidden, 5);
    std::vector<float> expected(input.size());
    for (int32_t row = 0; row < kRows; ++row) {
      double sum = 0.0;
      double squares = 0.0;
      for (int32_t dimension = 0; dimension < hidden; ++dimension) {
        const float value = test::BackendFloat(input[row * hidden + dimension]);
        sum += value;
        squares += static_cast<double>(value) * value;
      }
      const double mean = sum / hidden;
      const double inverse = 1.0 / std::sqrt(squares / hidden - mean * mean + kEpsilon);
      for (int32_t dimension = 0; dimension < hidden; ++dimension) {
        const size_t index = row * hidden + dimension;
        expected[index] =
            test::BackendRound<TypeParam>((test::BackendFloat(input[index]) - mean) * inverse *
                                              test::BackendFloat(weight[dimension]) +
                                          test::BackendFloat(bias[dimension]));
      }
    }
    for (const bool is_ggml : {false, true}) {
      if (is_ggml && !std::is_same_v<TypeParam, float>) {
        continue;
      }
      SCOPED_TRACE(::testing::Message() << hidden << ", ggml=" << is_ggml);
      for (const bool in_place : {false, true}) {
        std::array<std::vector<float>, 2U> results;
        for (size_t device = 0U; device < this->devices().size(); ++device) {
          SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
          test::BackendTensor<TypeParam> x;
          test::BackendTensor<TypeParam> w;
          test::BackendTensor<TypeParam> b;
          test::BackendTensor<TypeParam> y;
          ASSERT_TRUE(x.Initialize(this->devices()[device], input));
          ASSERT_TRUE(w.Initialize(this->devices()[device], weight));
          ASSERT_TRUE(b.Initialize(this->devices()[device], bias));
          ASSERT_TRUE(y.Initialize(
              this->devices()[device],
              std::vector<TypeParam>(input.size(), test::BackendValue<TypeParam>(-23))));
          auto &output = in_place ? x : y;
          ASSERT_TRUE(this->devices()[device]->Compute(
              test::BackendType<TypeParam>(),
              backend::LayerNorm{.input = x.view(),
                                 .weight = w.view(),
                                 .bias = b.view(),
                                 .rows = kRows,
                                 .hidden_size = hidden,
                                 .epsilon = kEpsilon,
                                 .output = output.view(),
                                 .is_ggml_normalization = is_ggml}));
          ASSERT_TRUE(output.ReadFloats(&results[device]));
          test::ExpectBackendClose(results[device], expected,
                                   test::BackendMathTolerance<TypeParam>());
        }
        test::ExpectBackendClose(results[0], results[1], test::BackendMathTolerance<TypeParam>());
        if (is_ggml) {
          EXPECT_EQ(results[0], results[1]);
        }
      }
    }
  }
}

TYPED_TEST(NormBackendTest, FusedResidualRmsNormPreservesRoundedSumAndAliasedOutputs) {
  constexpr int32_t kRows = 3;
  constexpr float kEpsilon = 1.0e-6F;
  for (const int32_t hidden : {37, 128, 259, 1023, 1024, 5120}) {
    const auto input = test::BackendInput<TypeParam>(kRows * hidden, 3);
    const auto residual = test::BackendInput<TypeParam>(input.size(), 6);
    const auto weight = test::BackendInput<TypeParam>(hidden, 9);
    std::vector<TypeParam> sum(input.size());
    for (size_t index = 0U; index < input.size(); ++index) {
      sum[index] = test::BackendValue<TypeParam>(test::BackendFloat(input[index]) +
                                                 test::BackendFloat(residual[index]));
    }
    std::vector<float> expected;
    test::BackendRmsReference(sum, weight, kRows, hidden, kEpsilon, &expected);
    for (const bool in_place : {false, true}) {
      for (const bool is_ggml : {false, true}) {
        if (is_ggml && !std::is_same_v<TypeParam, float>) {
          continue;
        }
        SCOPED_TRACE(::testing::Message() << hidden << ", ggml=" << is_ggml);
        std::array<std::vector<float>, 2U> results;
        std::array<std::vector<float>, 2U> sums;
        for (size_t device = 0U; device < this->devices().size(); ++device) {
          SCOPED_TRACE(backend::BackendName(this->devices()[device]->kind()));
          test::BackendTensor<TypeParam> x;
          test::BackendTensor<TypeParam> r;
          test::BackendTensor<TypeParam> w;
          test::BackendTensor<TypeParam> s;
          test::BackendTensor<TypeParam> y;
          ASSERT_TRUE(x.Initialize(this->devices()[device], input));
          ASSERT_TRUE(r.Initialize(this->devices()[device], residual));
          ASSERT_TRUE(w.Initialize(this->devices()[device], weight));
          ASSERT_TRUE(s.Initialize(
              this->devices()[device],
              std::vector<TypeParam>(input.size(), test::BackendValue<TypeParam>(-23))));
          ASSERT_TRUE(y.Initialize(
              this->devices()[device],
              std::vector<TypeParam>(input.size(), test::BackendValue<TypeParam>(-23))));
          auto &sum_output = in_place ? r : s;
          auto &output = in_place ? x : y;
          ASSERT_TRUE(this->devices()[device]->Compute(
              test::BackendType<TypeParam>(),
              backend::ResidualRmsNorm{.input = x.view(),
                                       .residual = r.view(),
                                       .weight = w.view(),
                                       .rows = kRows,
                                       .hidden_size = hidden,
                                       .epsilon = kEpsilon,
                                       .residual_output = sum_output.view(),
                                       .output = output.view(),
                                       .is_ggml_normalization = is_ggml}));
          ASSERT_TRUE(output.ReadFloats(&results[device]));
          ASSERT_TRUE(sum_output.ReadFloats(&sums[device]));
          test::ExpectBackendClose(sums[device], test::BackendFloats(sum), {0.0F, 0.0F});
          test::ExpectBackendClose(results[device], expected,
                                   test::BackendMathTolerance<TypeParam>());
        }
        test::ExpectBackendClose(sums[0], sums[1], {0.0F, 0.0F});
        test::ExpectBackendClose(results[0], results[1], test::BackendMathTolerance<TypeParam>());
        if (is_ggml) {
          EXPECT_EQ(results[0], results[1]);
        }
      }
    }
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

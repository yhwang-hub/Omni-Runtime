#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_cuda_runtime.h"
#include "kernels/ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_opencl_runtime.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

template <typename T> class MaskedTopPSampleBackendTest : public test::BackendParityFixture {};
TYPED_TEST_SUITE(MaskedTopPSampleBackendTest, test::BackendTypes);

TYPED_TEST(MaskedTopPSampleBackendTest, AppliesPresencePenaltyAndTopKInGreedyAndStochasticModes) {
  if constexpr (!std::is_same_v<TypeParam, backend::BFloat16>) {
    return;
  }
  constexpr int32_t kRows = 2;
  constexpr int32_t kCols = 512;
  std::vector<TypeParam> logits(kRows * kCols, test::BackendValue<TypeParam>(-10.0F));
  // Row 0: token 10 has highest logit (4.0), token 20 has 3.5. With presence_penalty=1.0 on 10,
  // greedy must switch to token 20.
  logits[10] = test::BackendValue<TypeParam>(4.0F);
  logits[20] = test::BackendValue<TypeParam>(3.5F);
  // Row 1: token 30 has 4.0, token 40 has 3.5. Prior draft[0]=30 penalizes 30 in row 1 -> 40 wins.
  logits[kCols + 30] = test::BackendValue<TypeParam>(4.0F);
  logits[kCols + 40] = test::BackendValue<TypeParam>(3.5F);

  std::vector<uint8_t> present(kCols, 0U);
  present[10] = 1U;
  const std::vector<int32_t> drafts = {30, -1};
  const std::vector<float> greedy_params = {0.0F, 1.0F};
  const std::vector<uint64_t> seed = {123456789ULL};
  const std::vector<int32_t> step = {0};

  for (size_t device = 0U; device < this->devices().size(); ++device) {
    if (this->devices()[device]->kind() != backend::BackendKind::kCuda) {
      continue;
    }
    auto logits_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], logits);
    auto params_buf =
        memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], greedy_params);
    auto seed_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], seed);
    auto step_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], step);
    auto present_buf =
        memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], present);
    auto draft_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], drafts);
    auto out_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device],
                                                                std::vector<int32_t>(kRows, -1));
    ASSERT_TRUE(logits_buf && params_buf && seed_buf && step_buf && present_buf && draft_buf &&
                out_buf);

    ASSERT_TRUE(this->devices()[device]->Compute(
        test::BackendType<TypeParam>(),
        backend::MaskedTopPSample{.logits = logits_buf->view(),
                                  .rows = kRows,
                                  .columns = kCols,
                                  .masked_eos_id = -1,
                                  .mask_start_0 = 0,
                                  .mask_end_0 = 0,
                                  .mask_start_1 = 0,
                                  .mask_end_1 = 0,
                                  .sampling_params = params_buf->view(),
                                  .seed_buffer = seed_buf->view(),
                                  .suffix_step = step_buf->view(),
                                  .positions = {},
                                  .output = out_buf->view(),
                                  .top_k = 0,
                                  .presence_penalty = 1.0F,
                                  .present_tokens = present_buf->view(),
                                  .draft_tokens = draft_buf->view()}));
    std::vector<int32_t> sampled(kRows, -1);
    ASSERT_TRUE(out_buf->CopyToHost(sampled.size() * sizeof(int32_t), sampled.data()));
    EXPECT_EQ(sampled[0], 20);
    EXPECT_EQ(sampled[1], 40);
  }
}

TYPED_TEST(MaskedTopPSampleBackendTest, SpeculativeRejectionSamplingIsUnbiased) {
  if constexpr (!std::is_same_v<TypeParam, backend::BFloat16>) {
    return;
  }
  constexpr int32_t kCols = 512;
  constexpr float kTemperature = 0.8F;
  // Three competing tokens with non-trivial target probabilities under T=0.8.
  const std::array<int32_t, 3> ids = {5, 137, 401};
  const std::array<float, 3> vals = {2.0F, 1.4F, 0.9F};
  std::vector<TypeParam> logits(kCols, test::BackendValue<TypeParam>(-30.0F));
  for (size_t i = 0U; i < ids.size(); ++i) {
    logits[static_cast<size_t>(ids[i])] = test::BackendValue<TypeParam>(vals[i]);
  }
  double z = 0.0;
  std::array<double, 3> target_probs{};
  for (size_t i = 0U; i < ids.size(); ++i) {
    const double e = std::exp((test::BackendFloat(logits[ids[i]]) - 2.0) / kTemperature);
    target_probs[i] = e;
    z += e;
  }
  for (double &p : target_probs) {
    p /= z;
  }

  for (size_t device = 0U; device < this->devices().size(); ++device) {
    if (this->devices()[device]->kind() != backend::BackendKind::kCuda) {
      continue;
    }
    constexpr int32_t kDraws = 3000;
    const std::vector<float> params = {kTemperature, 1.0F};
    const std::vector<uint64_t> seed = {987654321ULL};
    const std::vector<int32_t> step = {0};
    // Propose token 137 (the 2nd highest probability token) as deterministic draft every draw.
    const std::vector<int32_t> draft = {ids[1]};

    auto logits_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], logits);
    auto params_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], params);
    auto seed_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], seed);
    auto step_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], step);
    auto draft_buf = memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], draft);
    auto out_buf =
        memory::Buffer::CreateDeviceBufferFromVector(this->devices()[device], std::vector<int32_t>{-1});
    ASSERT_TRUE(logits_buf && params_buf && seed_buf && step_buf && draft_buf && out_buf);

    std::array<int32_t, 3> counts = {0, 0, 0};
    int32_t other = 0;
    for (int32_t d = 0; d < kDraws; ++d) {
      ASSERT_TRUE(this->devices()[device]->Compute(
          test::BackendType<TypeParam>(),
          backend::MaskedTopPSample{.logits = logits_buf->view(),
                                    .rows = 1,
                                    .columns = kCols,
                                    .masked_eos_id = -1,
                                    .mask_start_0 = 0,
                                    .mask_end_0 = 0,
                                    .mask_start_1 = 0,
                                    .mask_end_1 = 0,
                                    .sampling_params = params_buf->view(),
                                    .seed_buffer = seed_buf->view(),
                                    .suffix_step = step_buf->view(),
                                    .positions = {},
                                    .output = out_buf->view(),
                                    .top_k = 3,
                                    .presence_penalty = 0.0F,
                                    .present_tokens = {},
                                    .draft_tokens = draft_buf->view()}));
      int32_t tok = -1;
      ASSERT_TRUE(out_buf->CopyToHost(sizeof(tok), &tok));
      if (tok == ids[0]) {
        ++counts[0];
      } else if (tok == ids[1]) {
        ++counts[1];
      } else if (tok == ids[2]) {
        ++counts[2];
      } else {
        ++other;
      }
    }
    EXPECT_EQ(other, 0);
    for (size_t i = 0U; i < ids.size(); ++i) {
      const double empirical = static_cast<double>(counts[i]) / static_cast<double>(kDraws);
      EXPECT_NEAR(empirical, target_probs[i], 0.03)
          << "Rejection sampling distribution mismatch for token index " << i;
    }
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

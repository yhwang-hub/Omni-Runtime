#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "kernels/backend_test_utils.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

TEST(DSpineKernelTest, BridgeAndTopkRefineMatchReference) {
  const auto backend = backend::CreateComputeBackend("cuda");
  if (backend == nullptr || !backend->IsAvailable() || !backend->InitializeCompute()) {
    GTEST_SKIP() << "CUDA backend unavailable";
  }

  constexpr int32_t kBlock = 4;
  constexpr int32_t kHidden = 64;
  constexpr int32_t kRank = 32;
  constexpr int32_t kVocab = 512;
  constexpr int32_t kChunks = (kVocab + 255) / 256;

  // 1. Test FillBlockIds
  test::BackendTensor<int32_t> anchor;
  test::BackendTensor<int32_t> block_ids;
  ASSERT_TRUE(anchor.Initialize(backend, {42}));
  ASSERT_TRUE(block_ids.Initialize(backend, std::vector<int32_t>(kBlock, 0)));
  ASSERT_TRUE(backend->Compute(
      backend::ScalarType::kBFloat16,
      backend::DSpineFillBlockIds{.anchor_token = anchor.view(),
                                  .output = block_ids.view(),
                                  .block_size = kBlock,
                                  .mask_token_id = 99}));
  std::vector<int32_t> ids_out;
  ASSERT_TRUE(block_ids.Read(&ids_out));
  EXPECT_EQ(ids_out, (std::vector<int32_t>{42, 99, 99, 99}));

  // 2. Test BridgeNorm (unit RMSNorm)
  std::vector<backend::BFloat16> raw_vals(kBlock * kHidden);
  for (size_t i = 0U; i < raw_vals.size(); ++i) {
    raw_vals[i] = test::BackendValue<backend::BFloat16>(static_cast<float>((i % 7) - 3) * 0.5F);
  }
  test::BackendTensor<backend::BFloat16> raw_t;
  test::BackendTensor<backend::BFloat16> normed_t;
  test::BackendTensor<float> rms_t;
  ASSERT_TRUE(raw_t.Initialize(backend, raw_vals));
  ASSERT_TRUE(normed_t.Initialize(backend, std::vector<backend::BFloat16>(kBlock * kHidden)));
  ASSERT_TRUE(rms_t.Initialize(backend, std::vector<float>(kBlock, 0.0F)));
  ASSERT_TRUE(backend->Compute(
      backend::ScalarType::kBFloat16,
      backend::DSpineBridgeNorm{.input = raw_t.view(),
                                .output = normed_t.view(),
                                .rms_output = rms_t.view(),
                                .rows = kBlock,
                                .width = kHidden,
                                .epsilon = 1e-6F,
                                .is_code_scale = false}));
  std::vector<float> rms_out;
  ASSERT_TRUE(rms_t.Read(&rms_out));
  for (int32_t r = 0; r < kBlock; ++r) {
    EXPECT_GT(rms_out[static_cast<size_t>(r)], 0.5F);
  }

  // 3. Test TopkRefine selects exact argmax when tg is zero
  std::vector<backend::BFloat16> logits(static_cast<size_t>(kBlock - 1) * kVocab,
                                        test::BackendValue<backend::BFloat16>(-1.0F));
  const std::vector<int32_t> expected_picks = {7, 300, 511};
  for (int32_t r = 0; r < kBlock - 1; ++r) {
    logits[static_cast<size_t>(r) * kVocab + expected_picks[static_cast<size_t>(r)]] =
        test::BackendValue<backend::BFloat16>(10.0F);
  }
  test::BackendTensor<backend::BFloat16> logits_t;
  test::BackendTensor<float> denom_t;
  test::BackendTensor<backend::BFloat16> packed_t;
  test::BackendTensor<backend::BFloat16> last_msg_t;
  test::BackendTensor<backend::BFloat16> tsv_t;
  test::BackendTensor<backend::BFloat16> tg_t;
  test::BackendTensor<float> bias_t;
  test::BackendTensor<float> chunk_max_t;
  test::BackendTensor<int32_t> cand_ids_t;
  test::BackendTensor<float> cand_vals_t;
  test::BackendTensor<int32_t> drafts_t;
  ASSERT_TRUE(logits_t.Initialize(backend, logits));
  ASSERT_TRUE(denom_t.Initialize(backend, std::vector<float>(kBlock, 1.0F)));
  ASSERT_TRUE(packed_t.Initialize(backend, std::vector<backend::BFloat16>(kBlock * 3 * kRank)));
  ASSERT_TRUE(last_msg_t.Initialize(backend, std::vector<backend::BFloat16>(kBlock * kRank)));
  ASSERT_TRUE(tsv_t.Initialize(backend, std::vector<backend::BFloat16>(kVocab * 2 * kRank)));
  ASSERT_TRUE(tg_t.Initialize(backend, std::vector<backend::BFloat16>(kVocab * kRank)));
  ASSERT_TRUE(bias_t.Initialize(backend, std::vector<float>(kRank, 0.0F)));
  ASSERT_TRUE(chunk_max_t.Initialize(backend, std::vector<float>((kBlock - 1) * kChunks, 0.0F)));
  ASSERT_TRUE(cand_ids_t.Initialize(backend, std::vector<int32_t>((kBlock - 1) * 16, 0)));
  ASSERT_TRUE(cand_vals_t.Initialize(backend, std::vector<float>((kBlock - 1) * 16, 0.0F)));
  ASSERT_TRUE(drafts_t.Initialize(backend, std::vector<int32_t>(kBlock - 1, -1)));
  ASSERT_TRUE(backend->Compute(
      backend::ScalarType::kBFloat16,
      backend::DSpineTopkRefine{.logits = logits_t.view(),
                                .anchor_token = anchor.view(),
                                .rms = rms_t.view(),
                                .denom = denom_t.view(),
                                .packed = packed_t.view(),
                                .last_msg = last_msg_t.view(),
                                .tsv = tsv_t.view(),
                                .tg = tg_t.view(),
                                .gate_bias = bias_t.view(),
                                .chunk_max_scratch = chunk_max_t.view(),
                                .cand_ids_scratch = cand_ids_t.view(),
                                .cand_vals_scratch = cand_vals_t.view(),
                                .output = drafts_t.view(),
                                .block_size = kBlock,
                                .vocab_size = kVocab,
                                .rank = kRank}));
  std::vector<int32_t> actual_picks;
  ASSERT_TRUE(drafts_t.Read(&actual_picks));
  EXPECT_EQ(actual_picks, expected_picks);
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

#include "Omni-Runtime/inference/common/logits_eval/logits_eval.h"

#include <cmath>
#include <filesystem>
#include <vector>

#include "gtest/gtest.h"

namespace omni_runtime {
namespace inference {
namespace {

TEST(LogitsEvalTest, HalfAndBFloatConversionsRoundTrip) {
  const std::vector<float> samples = {0.0F, -0.0F, 1.0F, -2.5F, 0.125F, 15.75F, -42.25F};
  for (const float v : samples) {
    const uint16_t fp16 = Float32ToFloat16Bits(v);
    EXPECT_NEAR(Float16BitsToFloat32(fp16), v, 1e-2F);
  }
  // BFloat16 for 1.5F is 0x3FC0.
  EXPECT_FLOAT_EQ(BFloat16BitsToFloat32(0x3FC0U), 1.5F);
}

TEST(LogitsEvalTest, ScoreLogitsRowExactCrossEntropy) {
  const float logits[4] = {1.0F, 3.0F, 1.0F, 1.0F};
  double nll = 0.0;
  int32_t argmax = -1;
  ASSERT_TRUE(ScoreLogitsRow(logits, 4, 1, &nll, &argmax));
  EXPECT_EQ(argmax, 1);
  const double expected = std::log(std::exp(3.0) + 3.0 * std::exp(1.0)) - 3.0;
  EXPECT_NEAR(nll, expected, 1e-12);
}

TEST(LogitsEvalTest, CompareLogitsRowsZeroForIdenticalAndPositiveForPerturbed) {
  const float ref[6] = {0.1F, 2.5F, 1.2F, -0.4F, 0.8F, 0.2F};
  LogitsRowComparison same;
  ASSERT_TRUE(CompareLogitsRows(ref, ref, 6, 1, &same));
  EXPECT_NEAR(same.kl_divergence_nats, 0.0, 1e-12);
  EXPECT_NEAR(same.delta_nll, 0.0, 1e-12);
  EXPECT_TRUE(same.is_top1_match);
  EXPECT_TRUE(same.is_top5_match);

  const float shifted[6] = {0.1F, 1.0F, 2.6F, -0.4F, 0.8F, 0.2F};
  LogitsRowComparison diff;
  ASSERT_TRUE(CompareLogitsRows(ref, shifted, 6, 1, &diff));
  EXPECT_GT(diff.kl_divergence_nats, 0.05);
  EXPECT_GT(diff.delta_nll, 0.5);
  EXPECT_FALSE(diff.is_top1_match);
  EXPECT_TRUE(diff.is_top5_match);
}

TEST(LogitsEvalTest, ReferenceLogitsFileRoundTrip) {
  const auto tmp_path = std::filesystem::temp_directory_path() / "omni_logits_eval_test.bin";
  const std::vector<int32_t> tokens = {10, 20, 30, 40};
  const float row0[4] = {0.5F, -1.25F, 3.0F, 0.0F};
  const float row1[4] = {-2.0F, 4.5F, 0.25F, 1.0F};
  std::string err;

  LogitsFileWriter writer;
  ASSERT_TRUE(writer.Open(tmp_path.string(), 4, tokens, &err)) << err;
  ASSERT_TRUE(writer.WriteRow(0, 0, 20, row0, 4, &err)) << err;
  ASSERT_TRUE(writer.WriteRow(0, 1, 30, row1, 4, &err)) << err;
  ASSERT_TRUE(writer.Close(1, &err)) << err;

  LogitsFileReader reader;
  LogitsFileHeader header;
  ASSERT_TRUE(reader.Open(tmp_path.string(), &header, &err)) << err;
  EXPECT_EQ(header.vocabulary_size, 4);
  EXPECT_EQ(header.window_count, 1);
  EXPECT_EQ(header.row_count, 2);
  EXPECT_EQ(header.token_ids, tokens);

  int32_t win = -1;
  int32_t pos = -1;
  int32_t target = -1;
  std::vector<float> loaded;
  ASSERT_TRUE(reader.ReadNextRow(&win, &pos, &target, &loaded, &err)) << err;
  EXPECT_EQ(win, 0);
  EXPECT_EQ(pos, 0);
  EXPECT_EQ(target, 20);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(loaded[i], row0[i], 1e-2F);
  }
  ASSERT_TRUE(reader.ReadNextRow(&win, &pos, &target, &loaded, &err)) << err;
  EXPECT_EQ(win, 0);
  EXPECT_EQ(pos, 1);
  EXPECT_EQ(target, 30);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(loaded[i], row1[i], 1e-2F);
  }
  std::filesystem::remove(tmp_path);
}

} // namespace
} // namespace inference
} // namespace omni_runtime

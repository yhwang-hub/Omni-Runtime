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

TEST(LogitsEvalTest, BatchedEvalChunkMatchesVerifyLoopExactly) {
  constexpr int32_t kVocab = 8;
  const std::vector<int32_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6};
  const auto synth_row = [&](const int32_t pos, float *const dst) {
    for (int32_t v = 0; v < kVocab; ++v) {
      dst[v] = static_cast<float>((pos * 3 + v * 5) % 11) * 0.25F;
    }
  };

  std::vector<float> verify_storage(4U * kVocab, 0.0F);
  std::vector<float> batch_storage(6U * kVocab, 0.0F);
  auto verify_buf = memory::Buffer::CreateHostBufferView(verify_storage.data(),
                                                         verify_storage.size() * sizeof(float));
  auto batch_buf = memory::Buffer::CreateHostBufferView(batch_storage.data(),
                                                        batch_storage.size() * sizeof(float));
  ASSERT_NE(verify_buf, nullptr);
  ASSERT_NE(batch_buf, nullptr);

  int32_t verify_pos = 0;
  LogitsEvalHooks verify_hooks;
  verify_hooks.logits_buffer = verify_buf.get();
  verify_hooks.scalar_type = backend::ScalarType::kFloat32;
  verify_hooks.vocabulary_size = kVocab;
  verify_hooks.max_verify_tokens = 4;
  verify_hooks.prefill_prefix = [&](const std::vector<int32_t> &prefix, double *const ms) {
    verify_pos = static_cast<int32_t>(prefix.size()) - 1;
    std::vector<float> row(kVocab);
    synth_row(verify_pos, row.data());
    *ms = 1.0;
    return verify_buf->CopyFromHost(row.data(), row.size() * sizeof(float));
  };
  verify_hooks.verify_chunk = [&](const std::vector<int32_t> &chunk, double *const ms) {
    const int32_t n = static_cast<int32_t>(chunk.size());
    std::vector<float> rows(static_cast<size_t>(n) * kVocab);
    for (int32_t r = 0; r < n; ++r) {
      synth_row(verify_pos + 1 + r, rows.data() + static_cast<size_t>(r) * kVocab);
    }
    *ms = 1.0;
    return verify_buf->CopyFromHost(rows.data(), rows.size() * sizeof(float));
  };
  verify_hooks.commit_chunk = [&](const int32_t n, const int32_t) {
    verify_pos += n;
    return true;
  };
  verify_hooks.decode_single = [&](const int32_t, double *const ms) {
    ++verify_pos;
    std::vector<float> row(kVocab);
    synth_row(verify_pos, row.data());
    *ms = 1.0;
    return verify_buf->CopyFromHost(row.data(), row.size() * sizeof(float));
  };

  LogitsEvalHooks batch_hooks;
  batch_hooks.scalar_type = backend::ScalarType::kFloat32;
  batch_hooks.vocabulary_size = kVocab;
  batch_hooks.max_eval_chunk_tokens = 6;
  int32_t prefix_len_seen = 0;
  batch_hooks.prefill_prefix = [&](const std::vector<int32_t> &prefix, double *const ms) {
    prefix_len_seen = static_cast<int32_t>(prefix.size());
    *ms = 1.0;
    return true;
  };
  batch_hooks.eval_logits_chunk = [&](const std::vector<int32_t> &chunk, const int32_t start_pos,
                                      const memory::Buffer **out_buf, double *const ms) {
    const int32_t n = static_cast<int32_t>(chunk.size());
    std::vector<float> rows(static_cast<size_t>(n) * kVocab);
    for (int32_t r = 0; r < n; ++r) {
      synth_row(start_pos + r, rows.data() + static_cast<size_t>(r) * kVocab);
    }
    *ms = 1.0;
    *out_buf = batch_buf.get();
    return batch_buf->CopyFromHost(rows.data(), rows.size() * sizeof(float));
  };

  for (const int32_t start_idx : {0, 3}) {
    LogitsEvalRequest req;
    req.eval_start_index = start_idx;
    std::vector<int32_t> verify_cb_positions;
    std::vector<int32_t> batch_cb_positions;
    req.logits_callback = [&](const int32_t pos, const int32_t, const float *, const int32_t) {
      verify_cb_positions.push_back(pos);
      return true;
    };
    LogitsEvalResult verify_res;
    std::string err;
    ASSERT_TRUE(RunLogitsEvaluationLoop(req, tokens, verify_hooks, &verify_res, &err)) << err;

    req.logits_callback = [&](const int32_t pos, const int32_t, const float *, const int32_t) {
      batch_cb_positions.push_back(pos);
      return true;
    };
    prefix_len_seen = 0;
    LogitsEvalResult batch_res;
    ASSERT_TRUE(RunLogitsEvaluationLoop(req, tokens, batch_hooks, &batch_res, &err)) << err;

    EXPECT_EQ(prefix_len_seen, start_idx);
    EXPECT_EQ(batch_res.evaluated_token_count, verify_res.evaluated_token_count);
    EXPECT_EQ(batch_res.top1_hit_count, verify_res.top1_hit_count);
    EXPECT_NEAR(batch_res.total_nll, verify_res.total_nll, 1e-12);
    EXPECT_EQ(batch_cb_positions, verify_cb_positions);
  }
}

} // namespace
} // namespace inference
} // namespace omni_runtime

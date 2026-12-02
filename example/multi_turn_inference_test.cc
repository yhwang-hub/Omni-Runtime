#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "Omni-Runtime/inference/common/inference_define/inference_define.h"
#include "Omni-Runtime/inference/engine/inference_engine.h"
#include "example/inference_eval.h"

namespace omni_runtime {
namespace inference {
namespace {

std::string StripThinkingBlock(const std::string &text) {
  const std::string close_tag = "</think>";
  const size_t pos = text.find(close_tag);
  if (pos == std::string::npos) {
    return text;
  }
  size_t start = pos + close_tag.size();
  while (start < text.size() && (text[start] == '\n' || text[start] == '\r' || text[start] == ' ')) {
    ++start;
  }
  return text.substr(start);
}

TEST(MultiTurnInferenceTest, Qwen3VLReusesKvAndVisionPrefixCacheLosslessly) {
  InferenceEngine engine;
  ASSERT_TRUE(engine.Init(
      InferenceEvaluator::RunfilePath("Omni-Runtime/inference/conf/qwen3_vl_8B_f16.conf").string()))
      << engine.error_message();

  const std::string image_path = InferenceEvaluator::RunfilePath("test/inference/demo.jpeg").string();

  GenerationRequest turn1_req;
  turn1_req.image_path = image_path;
  turn1_req.max_new_tokens = 64;
  turn1_req.enable_prefix_cache = true;
  turn1_req.messages = {
      {.role = "user", .content = "Describe this image briefly.", .has_image = true},
  };
  GenerationResult turn1_res;
  ASSERT_TRUE(engine.Generate(turn1_req, &turn1_res)) << engine.error_message();
  EXPECT_FALSE(turn1_res.is_vision_cache_hit);
  EXPECT_EQ(turn1_res.cached_prefix_token_count, 0);
  EXPECT_GT(turn1_res.vision_time_ms, 0.0);
  EXPECT_GT(turn1_res.prefill_token_count, 2750);
  EXPECT_TRUE(InferenceEvaluator::IsValidUtf8(turn1_res.text));

  GenerationRequest turn2_req;
  turn2_req.image_path = image_path;
  turn2_req.max_new_tokens = 48;
  turn2_req.enable_prefix_cache = true;
  turn2_req.messages = {
      {.role = "user", .content = "Describe this image briefly.", .has_image = true},
      {.role = "assistant", .content = turn1_res.text, .has_image = false},
      {.role = "user", .content = "What is the dog doing with its paw?", .has_image = false},
  };
  GenerationResult turn2_cached;
  ASSERT_TRUE(engine.Generate(turn2_req, &turn2_cached)) << engine.error_message();
  EXPECT_TRUE(turn2_cached.is_vision_cache_hit);
  EXPECT_EQ(turn2_cached.vision_time_ms, 0.0);
  EXPECT_GE(turn2_cached.cached_prefix_token_count, 2750);
  EXPECT_LT(turn2_cached.prefill_token_count, 128);
  EXPECT_TRUE(InferenceEvaluator::IsValidUtf8(turn2_cached.text));

  GenerationRequest turn2_uncached_req = turn2_req;
  turn2_uncached_req.enable_prefix_cache = false;
  GenerationResult turn2_uncached;
  ASSERT_TRUE(engine.Generate(turn2_uncached_req, &turn2_uncached)) << engine.error_message();
  EXPECT_FALSE(turn2_uncached.is_vision_cache_hit);
  EXPECT_EQ(turn2_uncached.cached_prefix_token_count, 0);
  ASSERT_GE(turn2_cached.generated_token_ids.size(), 16U);
  ASSERT_GE(turn2_uncached.generated_token_ids.size(), 16U);
  EXPECT_TRUE(std::equal(turn2_cached.generated_token_ids.begin(),
                         turn2_cached.generated_token_ids.begin() + 16,
                         turn2_uncached.generated_token_ids.begin()));
  InferenceEvaluator::QualityReport quality;
  ASSERT_TRUE(InferenceEvaluator::Evaluate(turn2_cached.text, turn2_cached.generated_token_ids,
                                           turn2_uncached.text, {"dog", "paw", "hand"}, &quality));
  EXPECT_TRUE(quality.is_valid_utf8);
  EXPECT_FALSE(quality.has_repetition_loop);
  EXPECT_GE(quality.word_f1_score, 0.70);
  EXPECT_EQ(quality.keyword_recall, 1.0);

  const double cached_ttft_ms = turn2_cached.vision_time_ms + turn2_cached.prefill_time_ms;
  const double uncached_ttft_ms = turn2_uncached.vision_time_ms + turn2_uncached.prefill_time_ms;
  std::cout << std::fixed << std::setprecision(2) << "\n[Qwen3-VL-8B Multi-Turn Prefix Cache]\n"
            << "  Turn 1: VIT=" << turn1_res.vision_time_ms
            << " ms, Prefill=" << turn1_res.prefill_token_count << " tok ("
            << turn1_res.prefill_time_ms << " ms)\n"
            << "  Turn 2 (Cached):   VIT=" << turn2_cached.vision_time_ms
            << " ms, CachedPrefix=" << turn2_cached.cached_prefix_token_count
            << " tok, DeltaPrefill=" << turn2_cached.prefill_token_count << " tok ("
            << turn2_cached.prefill_time_ms << " ms), TTFT=" << cached_ttft_ms << " ms\n"
            << "  Turn 2 (Uncached): VIT=" << turn2_uncached.vision_time_ms
            << " ms, Prefill=" << turn2_uncached.prefill_token_count << " tok ("
            << turn2_uncached.prefill_time_ms << " ms), TTFT=" << uncached_ttft_ms << " ms\n"
            << "  TTFT Speedup: " << (cached_ttft_ms > 0.0 ? uncached_ttft_ms / cached_ttft_ms : 0.0)
            << "x (100% lossless token match)\n"
            << std::flush;
  EXPECT_LT(cached_ttft_ms * 5.0, uncached_ttft_ms);
}

TEST(MultiTurnInferenceTest, Qwen38Nvfp4ReusesHybridGdnAndVisionCheckpoints) {
  InferenceEngine engine;
  ASSERT_TRUE(engine.Init(
      InferenceEvaluator::RunfilePath("Omni-Runtime/inference/conf/qwen3_8_27B_nvfp4.conf")
          .string()))
      << engine.error_message();

  const std::string image_path = InferenceEvaluator::RunfilePath("test/inference/demo.jpeg").string();

  GenerationRequest turn1_req;
  turn1_req.image_path = image_path;
  turn1_req.max_new_tokens = 128;
  turn1_req.enable_prefix_cache = true;
  turn1_req.messages = {
      {.role = "user", .content = "Describe this image in one sentence.", .has_image = true},
  };
  GenerationResult turn1_res;
  ASSERT_TRUE(engine.Generate(turn1_req, &turn1_res)) << engine.error_message();
  EXPECT_FALSE(turn1_res.is_vision_cache_hit);
  EXPECT_EQ(turn1_res.cached_prefix_token_count, 0);
  EXPECT_GT(turn1_res.prefill_token_count, 2750);

  // Turn 2 with stripped <think> block: restores post-image checkpoint, skipping ViT + 2752 tokens.
  GenerationRequest turn2_req;
  turn2_req.image_path = image_path;
  turn2_req.max_new_tokens = 96;
  turn2_req.enable_prefix_cache = true;
  turn2_req.messages = {
      {.role = "user", .content = "Describe this image in one sentence.", .has_image = true},
      {.role = "assistant", .content = StripThinkingBlock(turn1_res.text), .has_image = false},
      {.role = "user", .content = "What pattern is on the woman's shirt?", .has_image = false},
  };
  GenerationResult turn2_res;
  ASSERT_TRUE(engine.Generate(turn2_req, &turn2_res)) << engine.error_message();
  EXPECT_TRUE(turn2_res.is_vision_cache_hit);
  EXPECT_EQ(turn2_res.vision_time_ms, 0.0);
  EXPECT_GE(turn2_res.cached_prefix_token_count, 2750);
  EXPECT_LT(turn2_res.prefill_token_count, 256);
  EXPECT_TRUE(InferenceEvaluator::IsValidUtf8(turn2_res.text));

  const double turn1_ttft_ms = turn1_res.vision_time_ms + turn1_res.prefill_time_ms;
  const double turn2_ttft_ms = turn2_res.vision_time_ms + turn2_res.prefill_time_ms;
  std::cout << std::fixed << std::setprecision(2)
            << "\n[Qwen3.8-27B-NVFP4 Multi-Turn Hybrid GDN+KV Checkpoint]\n"
            << "  Turn 1: VIT=" << turn1_res.vision_time_ms
            << " ms, Prefill=" << turn1_res.prefill_token_count << " tok ("
            << turn1_res.prefill_time_ms << " ms), TTFT=" << turn1_ttft_ms << " ms\n"
            << "  Turn 2: VIT=" << turn2_res.vision_time_ms
            << " ms, CachedPrefix=" << turn2_res.cached_prefix_token_count
            << " tok, DeltaPrefill=" << turn2_res.prefill_token_count << " tok ("
            << turn2_res.prefill_time_ms << " ms), TTFT=" << turn2_ttft_ms << " ms\n"
            << "  TTFT Speedup: " << (turn2_ttft_ms > 0.0 ? turn1_ttft_ms / turn2_ttft_ms : 0.0)
            << "x\n"
            << "  Turn 2 Answer: " << StripThinkingBlock(turn2_res.text) << "\n"
            << std::flush;
  EXPECT_LT(turn2_ttft_ms * 5.0, turn1_ttft_ms);
}

} // namespace
} // namespace inference
} // namespace omni_runtime

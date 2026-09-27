#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "Omni-Runtime/inference/common/inference_define/inference_define.h"
#include "Omni-Runtime/inference/engine/inference_engine.h"
#include "Omni-Runtime/models/qwen3_vl/model.h"
#include "Omni-Runtime/utils/utils.h"
#include "example/inference_eval.h"

namespace omni_runtime {
namespace inference {

class Qwen3VLInferenceTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    engine_ = std::make_unique<InferenceEngine>();
    ASSERT_TRUE(engine_->Init(
        InferenceEvaluator::RunfilePath("Omni-Runtime/inference/conf/qwen3_vl_8B_f16.conf")
            .string()))
        << engine_->error_message();
    expected_backend_name_ = "native_" + engine_->compute_backend() + "(omni-runtime)";
  }

  static void TearDownTestSuite() {
    engine_.reset();
  }

  static inline std::unique_ptr<InferenceEngine> engine_;
  static inline std::string expected_backend_name_;
};

TEST_F(Qwen3VLInferenceTest, EvaluatesMultimodalQualityAndThroughput) {
  auto &engine = *engine_;
  std::string reference_text;
  ASSERT_TRUE(InferenceEvaluator::ReadTextFile("test/inference/qwen3_vl_8b_fp16_long.txt",
                                               &reference_text));
  GenerationRequest request;
  request.prompt = "Describe this image.";
  request.image_path = InferenceEvaluator::RunfilePath("test/inference/demo.jpeg").string();
  request.max_new_tokens = 512;
  request.is_speculative_enabled = true;

  GenerationResult result;
  std::string streamed_text;
  size_t callback_count = 0U;
  bool has_generate_returned = false;
  request.stream_callback = [&](const std::string &chunk) {
    EXPECT_FALSE(has_generate_returned);
    EXPECT_FALSE(chunk.empty());
    ++callback_count;
    streamed_text += chunk;
    std::cout << chunk << std::flush;
    return true;
  };
  const auto start = std::chrono::steady_clock::now();
  ASSERT_TRUE(engine.Generate(request, &result)) << engine.error_message();
  has_generate_returned = true;
  const double wall_time_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  const std::vector<std::string> required_keywords = {
      "woman", "dog", "beach", "sand", "plaid", "paw", "ocean",
  };
  InferenceEvaluator::QualityReport quality;
  ASSERT_TRUE(InferenceEvaluator::Evaluate(result.text, result.generated_token_ids, reference_text,
                                           required_keywords, &quality));
  InferenceEvaluator::PrintReport("Qwen3-VL-8B-FP16", result, wall_time_ms, 15.0, quality);

  EXPECT_EQ(result.backend_name, expected_backend_name_);
  EXPECT_GT(callback_count, 1U);
  EXPECT_EQ(streamed_text, result.text);
  EXPECT_FALSE(result.is_cancelled);
  EXPECT_EQ(result.input_image_size.width_pixels, 2048);
  EXPECT_EQ(result.input_image_size.height_pixels, 1365);
  EXPECT_EQ(result.resized_image_size.width_pixels, 2048);
  EXPECT_EQ(result.resized_image_size.height_pixels, 1376);
  EXPECT_EQ(result.vision_token_count, 2752);
  EXPECT_EQ(result.prefill_token_count, 2766);
  EXPECT_EQ(result.decode_token_count + 1, result.generated_token_ids.size());
  EXPECT_TRUE(quality.is_valid_utf8);
  EXPECT_FALSE(quality.has_repetition_loop);
  EXPECT_GE(quality.keyword_recall, 0.75);
  EXPECT_GE(quality.word_f1_score, 0.50);
  EXPECT_GT(result.decode_tokens_per_second(), 0.0);

  const size_t gpu_memory_bytes = result.gpu_memory_bytes;
  GenerationResult repeat_result;
  request.stream_callback = {};
  ASSERT_TRUE(engine.Generate(request, &repeat_result)) << engine.error_message();
  EXPECT_EQ(repeat_result.gpu_memory_bytes, gpu_memory_bytes);
  EXPECT_EQ(repeat_result.generated_token_ids, result.generated_token_ids);
}

TEST_F(Qwen3VLInferenceTest, VerifiesSpeculativeLosslessEquivalence) {
  auto &engine = *engine_;
  GenerationRequest baseline_request;
  baseline_request.prompt = "Repeat the following list exactly: alpha, beta, gamma, delta, "
                            "epsilon, alpha, beta, gamma, delta, epsilon.";
  baseline_request.max_new_tokens = 48;
  baseline_request.is_speculative_enabled = false;
  GenerationResult baseline_result;
  ASSERT_TRUE(engine.Generate(baseline_request, &baseline_result)) << engine.error_message();

  GenerationRequest spec_request = baseline_request;
  spec_request.is_speculative_enabled = true;
  GenerationResult spec_result;
  ASSERT_TRUE(engine.Generate(spec_request, &spec_result)) << engine.error_message();

  EXPECT_EQ(spec_result.generated_token_ids, baseline_result.generated_token_ids);
  EXPECT_EQ(spec_result.text, baseline_result.text);
  EXPECT_TRUE(InferenceEvaluator::IsValidUtf8(spec_result.text));
  std::cout << std::fixed << std::setprecision(2)
            << "\n[Qwen3-VL-8B-FP16 Speculative A/B] Baseline: "
            << baseline_result.decode_tokens_per_second() << " tokens/s -> Speculative: "
            << spec_result.decode_tokens_per_second() << " tokens/s (accepted="
            << spec_result.speculative_accepted_count << "/"
            << spec_result.speculative_draft_count << ", "
            << spec_result.average_tokens_per_step() << " tok/step)\n"
            << std::flush;
}

TEST_F(Qwen3VLInferenceTest, CancelsAndResumesTextGeneration) {
  auto &engine = *engine_;
  GenerationRequest request;
  request.prompt = "Describe this image.";
  request.max_new_tokens = 8;
  GenerationResult result;
  std::string streamed_text;
  size_t callback_count = 0U;
  request.stream_callback = [&](const std::string &chunk) {
    streamed_text += chunk;
    ++callback_count;
    return false;
  };
  ASSERT_TRUE(engine.Generate(request, &result)) << engine.error_message();
  EXPECT_EQ(result.backend_name, expected_backend_name_);
  EXPECT_TRUE(result.is_cancelled);
  EXPECT_EQ(callback_count, 1U);
  EXPECT_EQ(result.generated_token_ids.size(), 1U);
  EXPECT_EQ(result.text, streamed_text);
  EXPECT_EQ(result.decode_token_count, 0);
  EXPECT_EQ(result.decode_time_ms, 0.0);
  EXPECT_EQ(result.decode_tokens_per_second(), 0.0);
  EXPECT_EQ(result.vision_time_ms, 0.0);
  EXPECT_EQ(result.input_image_size.width_pixels, 0);
  EXPECT_EQ(result.input_image_size.height_pixels, 0);
  EXPECT_EQ(result.resized_image_size.width_pixels, 0);
  EXPECT_EQ(result.resized_image_size.height_pixels, 0);

  const size_t gpu_memory_bytes = result.gpu_memory_bytes;
  request.max_new_tokens = 1;
  request.stream_callback = {};
  ASSERT_TRUE(engine.Generate(request, &result)) << engine.error_message();
  EXPECT_FALSE(result.is_cancelled);
  EXPECT_EQ(result.generated_token_ids.size(), 1U);
  EXPECT_EQ(result.text, streamed_text);
  EXPECT_EQ(result.decode_token_count, 0);
  EXPECT_EQ(result.decode_time_ms, 0.0);
  EXPECT_EQ(result.gpu_memory_bytes, gpu_memory_bytes);
}

TEST_F(Qwen3VLInferenceTest, RejectsReentryAndReportsCallbackExceptions) {
  auto &engine = *engine_;
  GenerationRequest request;
  request.prompt = "Describe this image.";
  request.max_new_tokens = 1;
  GenerationResult result;
  request.stream_callback = [&](const std::string &) {
    GenerationResult nested_result;
    EXPECT_FALSE(engine.Generate(request, &nested_result));
    return true;
  };
  bool is_successful = false;
  ::testing::internal::CaptureStderr();
  EXPECT_NO_THROW(is_successful = engine.Generate(request, &result));
  const std::string reentry_log = ::testing::internal::GetCapturedStderr();
  EXPECT_TRUE(is_successful) << engine.error_message();
  EXPECT_EQ(reentry_log, "[2] Cannot reenter generation from a stream callback\n");

  request.stream_callback = [](const std::string &) -> bool {
    throw std::runtime_error("stream callback test error");
  };
  ::testing::internal::CaptureStderr();
  EXPECT_NO_THROW(is_successful = engine.Generate(request, &result));
  const std::string callback_log = ::testing::internal::GetCapturedStderr();
  EXPECT_FALSE(is_successful);
  EXPECT_EQ(callback_log, "[2] Text stream callback failed: stream callback test error\n");
  EXPECT_NE(engine.error_message().find("stream callback test error"), std::string::npos);
  request.stream_callback = {};
  ASSERT_TRUE(engine.Generate(request, &result)) << engine.error_message();
  EXPECT_FALSE(result.is_cancelled);
}

TEST_F(Qwen3VLInferenceTest, ResetsResidentStateAfterCancellingDecodedTokens) {
  auto &engine = *engine_;
  GenerationRequest request;
  request.prompt = "Describe this image.";
  request.max_new_tokens = 8;
  GenerationResult reference;
  ASSERT_TRUE(engine.Generate(request, &reference)) << engine.error_message();
  ASSERT_GT(reference.generated_token_ids.size(), 3U);
  std::string streamed_text;
  size_t callback_count = 0U;
  request.stream_callback = [&](const std::string &chunk) {
    streamed_text += chunk;
    return ++callback_count < 3U;
  };
  GenerationResult cancelled;
  ASSERT_TRUE(engine.Generate(request, &cancelled)) << engine.error_message();
  EXPECT_TRUE(cancelled.is_cancelled);
  EXPECT_EQ(callback_count, 3U);
  EXPECT_EQ(cancelled.decode_token_count, 2);
  EXPECT_EQ(cancelled.generated_token_ids,
            (std::vector<int32_t>(reference.generated_token_ids.begin(),
                                  reference.generated_token_ids.begin() + 3)));
  EXPECT_EQ(cancelled.text, streamed_text);
  EXPECT_EQ(cancelled.prompt_token_ids, reference.prompt_token_ids);
  EXPECT_EQ(cancelled.gpu_memory_bytes, reference.gpu_memory_bytes);
  request.stream_callback = {};
  GenerationResult resumed;
  ASSERT_TRUE(engine.Generate(request, &resumed)) << engine.error_message();
  EXPECT_EQ(resumed.generated_token_ids, reference.generated_token_ids);
  EXPECT_EQ(resumed.text, reference.text);
  EXPECT_EQ(resumed.prompt_token_ids, reference.prompt_token_ids);
  EXPECT_EQ(resumed.gpu_memory_bytes, reference.gpu_memory_bytes);
}

TEST_F(Qwen3VLInferenceTest, RejectsInvalidRequestsAndRecovers) {
  auto &engine = *engine_;
  GenerationRequest request;
  GenerationResult result;
  request.max_new_tokens = 1;
  EXPECT_FALSE(engine.Generate(request, &result));
  request.prompt = "Hello";
  EXPECT_FALSE(engine.Generate(request, nullptr));
  request.max_new_tokens = 0;
  EXPECT_FALSE(engine.Generate(request, &result));
  request.max_new_tokens = -1;
  EXPECT_FALSE(engine.Generate(request, &result));
  request.max_new_tokens = 1;
  request.image_path = "missing-qwen3-vl-image.jpeg";
  EXPECT_FALSE(engine.Generate(request, &result));
  request.image_path.clear();
  request.max_new_tokens = std::numeric_limits<int32_t>::max();
  EXPECT_FALSE(engine.Generate(request, &result));
  EXPECT_NE(engine.error_message().find("context capacity"), std::string::npos);
  request.max_new_tokens = 1;
  ASSERT_TRUE(engine.Generate(request, &result)) << engine.error_message();
  EXPECT_EQ(result.backend_name, expected_backend_name_);
  EXPECT_EQ(result.generated_token_ids.size(), 1U);
  EXPECT_EQ(result.decode_token_count, 0);
}

} // namespace inference
} // namespace omni_runtime

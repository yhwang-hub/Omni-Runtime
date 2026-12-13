#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "Omni-Runtime/inference/engine/inference_engine.h"
#include "Omni-Runtime/models/qwen4/model.h"
#include "example/inference_eval.h"

namespace omni_runtime::inference {
namespace {

class Qwen4Fp8InferenceTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    engine_ = std::make_unique<InferenceEngine>();
    ASSERT_TRUE(engine_->Init(
        InferenceEvaluator::RunfilePath("Omni-Runtime/inference/conf/qwen4-35b-A3B-fp8.conf")
            .string()))
        << engine_->error_message();
  }

  static void TearDownTestSuite() {
    engine_.reset();
  }

  static inline std::unique_ptr<InferenceEngine> engine_;
};

TEST_F(Qwen4Fp8InferenceTest, EvaluatesMultimodalQualityAndThroughput) {
  const auto *const model = dynamic_cast<const qwen4::Qwen4Model *>(engine_->model());
  ASSERT_NE(model, nullptr);
  const auto &config = model->model_config();
  EXPECT_EQ(config.expert_quantization, qwen4::ExpertQuantization::kFp8Block128);
  EXPECT_EQ(config.layer_count, 40);
  EXPECT_EQ(config.hidden_size, 2048);
  EXPECT_EQ(config.vocabulary_size, 248320);
  EXPECT_EQ(config.rotary_size, 64);
  EXPECT_EQ(config.expert_count, 256);
  EXPECT_EQ(config.expert_used_count, 8);
  EXPECT_EQ(config.hc_count, 4);

  std::string reference_text;
  ASSERT_TRUE(InferenceEvaluator::ReadTextFile("test/inference/qwen3_8_27b_llama.txt",
                                               &reference_text));
  GenerationRequest request;
  request.prompt = "Describe this image.";
  request.image_path = InferenceEvaluator::RunfilePath("test/inference/demo.jpeg").string();
  request.max_new_tokens = 256;
  request.is_speculative_enabled = true;
  std::string streamed;
  request.stream_callback = [&streamed](const std::string &chunk) {
    streamed += chunk;
    std::cout << chunk << std::flush;
    return true;
  };
  GenerationResult result;
  const auto start = std::chrono::steady_clock::now();
  ASSERT_TRUE(engine_->Generate(request, &result)) << engine_->error_message();
  const double wall_time_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  const std::vector<std::string> required_keywords = {
      "woman", "dog", "beach", "sand", "ocean",
  };
  InferenceEvaluator::QualityReport quality;
  ASSERT_TRUE(InferenceEvaluator::Evaluate(result.text, result.generated_token_ids, reference_text,
                                           required_keywords, &quality));
  InferenceEvaluator::PrintReport("Qwen4-35B-A3B-FP8", result, wall_time_ms, 0.0, quality);
  EXPECT_EQ(result.backend_name, "native_" + engine_->compute_backend() + "(omni-runtime)");
  EXPECT_EQ(result.text, streamed);
  EXPECT_GT(result.vision_token_count, 0);
  ASSERT_FALSE(result.generated_token_ids.empty());
  EXPECT_EQ(result.decode_token_count + 1, result.generated_token_ids.size());
  EXPECT_TRUE(quality.is_valid_utf8);
  EXPECT_FALSE(quality.has_repetition_loop);
  EXPECT_GE(quality.keyword_recall, 0.60);
  EXPECT_GT(result.decode_tokens_per_second(), 0.0);
  if (model->dflash2_model() != nullptr) {
    EXPECT_GT(result.average_tokens_per_step(), 1.8);
    EXPECT_GT(result.speculative_accepted_count, 0);
  }
}

TEST_F(Qwen4Fp8InferenceTest, VerifiesSpeculativeConsistencyAndSpeedup) {
  GenerationRequest baseline_request;
  baseline_request.prompt = "Repeat the following list exactly: alpha, beta, gamma, delta, "
                            "epsilon, alpha, beta, gamma, delta, epsilon.";
  baseline_request.max_new_tokens = 48;
  baseline_request.is_speculative_enabled = false;
  GenerationResult baseline_result;
  ASSERT_TRUE(engine_->Generate(baseline_request, &baseline_result)) << engine_->error_message();

  GenerationRequest spec_request = baseline_request;
  spec_request.is_speculative_enabled = true;
  GenerationResult spec_result;
  ASSERT_TRUE(engine_->Generate(spec_request, &spec_result)) << engine_->error_message();

  InferenceEvaluator::QualityReport quality;
  ASSERT_TRUE(InferenceEvaluator::Evaluate(spec_result.text, spec_result.generated_token_ids,
                                           baseline_result.text,
                                           {"alpha", "beta", "gamma", "delta", "epsilon"},
                                           &quality));
  EXPECT_TRUE(quality.is_valid_utf8);
  EXPECT_FALSE(quality.has_repetition_loop);
  EXPECT_GE(quality.word_f1_score, 0.85);
  EXPECT_EQ(quality.keyword_recall, 1.0);
  EXPECT_GT(spec_result.speculative_accepted_count, 0);
  std::cout << std::fixed << std::setprecision(2)
            << "\n[Qwen4-35B-A3B-FP8 DFlash2-FP8 A/B] Baseline: "
            << baseline_result.decode_tokens_per_second() << " tokens/s -> Speculative: "
            << spec_result.decode_tokens_per_second() << " tokens/s (accepted="
            << spec_result.speculative_accepted_count << "/"
            << spec_result.speculative_draft_count << ", "
            << spec_result.average_tokens_per_step() << " tok/step)\n"
            << std::flush;
  EXPECT_GT(spec_result.decode_tokens_per_second(), baseline_result.decode_tokens_per_second());
}

TEST_F(Qwen4Fp8InferenceTest, ResetsStateAfterCancellation) {
  GenerationRequest request;
  request.prompt = "What is the capital of France?";
  request.max_new_tokens = 8;
  request.stream_callback = [](const std::string &) { return false; };
  GenerationResult first;
  ASSERT_TRUE(engine_->Generate(request, &first)) << engine_->error_message();
  ASSERT_EQ(first.generated_token_ids.size(), 1U);
  EXPECT_TRUE(first.is_cancelled);

  request.stream_callback = {};
  request.max_new_tokens = 1;
  GenerationResult second;
  ASSERT_TRUE(engine_->Generate(request, &second)) << engine_->error_message();
  EXPECT_EQ(first.generated_token_ids, second.generated_token_ids);
  EXPECT_EQ(first.text, second.text);
  EXPECT_FALSE(second.is_cancelled);
  EXPECT_EQ(second.decode_time_ms, 0.0);
}

TEST_F(Qwen4Fp8InferenceTest, RejectsInvalidRequests) {
  GenerationResult result;
  GenerationRequest request;
  EXPECT_FALSE(engine_->Generate(request, &result));
  request.prompt = "Hello";
  request.max_new_tokens = 1;
  EXPECT_FALSE(engine_->Generate(request, nullptr));
  request.image_path = "/nonexistent/omni-runtime-image.jpeg";
  EXPECT_FALSE(engine_->Generate(request, &result));
  request.image_path.clear();
  request.max_new_tokens = 8192;
  EXPECT_FALSE(engine_->Generate(request, &result));
}

} // namespace
} // namespace omni_runtime::inference

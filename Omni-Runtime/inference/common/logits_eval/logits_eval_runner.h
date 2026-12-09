#pragma once

#include <functional>
#include <string>
#include <vector>

#include "Omni-Runtime/inference/common/logits_eval/logits_eval_define.h"
#include "Omni-Runtime/inference/engine/inference_engine.h"

namespace omni_runtime {
namespace inference {

class LogitsEvalRunner final {
public:
  static bool Run(InferenceEngine *const engine, const LogitsCorpusEvalConfig &config,
                  const LogitsWindowProgressCallback &progress_callback,
                  const std::function<bool()> &is_cancelled_callback,
                  LogitsCorpusEvalSummary *const summary, std::string *const error_message);

private:
  struct WindowSpec final {
    int32_t start_token = 0;
    int32_t length_tokens = 0;
    int32_t eval_start_index = 0;
  };

  static bool ReadFileToString(const std::string &path, std::string *const output);
  static bool BuildWindows(const int32_t total_tokens, const LogitsCorpusEvalConfig &config,
                           std::vector<WindowSpec> *const windows);
  static double ComputePercentile(std::vector<double> values, const double percentile);
};

} // namespace inference
} // namespace omni_runtime

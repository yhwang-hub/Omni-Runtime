#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/inference/common/inference_define/inference_define.h"
#include "Omni-Runtime/inference/common/logits_eval/logits_eval_define.h"
#include "Omni-Runtime/memory/buffer.h"

namespace omni_runtime {
namespace inference {

float Float16BitsToFloat32(const uint16_t bits);
uint16_t Float32ToFloat16Bits(const float value);
float BFloat16BitsToFloat32(const uint16_t bits);

// Copies [rows, vocab_size] logits from a device/host buffer and converts to FP32.
bool CopyLogitsBufferToFloat32(const memory::Buffer &logits_buffer,
                               const backend::ScalarType dtype, const int32_t rows,
                               const int32_t vocab_size, std::vector<float> *const out_logits,
                               std::string *const error_message);

// Computes exact FP64 negative log-likelihood -log softmax(logits)[target] and argmax token id.
bool ScoreLogitsRow(const float *const logits, const int32_t vocab_size,
                    const int32_t target_token_id, double *const nll_out,
                    int32_t *const argmax_out);

// Computes KL(P_ref || P_cand), delta NLL, and Top-1/Top-5 agreement in FP64.
bool CompareLogitsRows(const float *const ref_logits, const float *const cand_logits,
                       const int32_t vocab_size, const int32_t target_token_id,
                       LogitsRowComparison *const comparison);

// Shared multi-step logits evaluation loop reused by all text-generation model executors.
bool RunLogitsEvaluationLoop(const LogitsEvalRequest &request,
                             const std::vector<int32_t> &tokens, const LogitsEvalHooks &hooks,
                             LogitsEvalResult *const result, std::string *const error_message);

// Streaming FP16 binary writer for reference logits (used to compute KLD across quantizations).
class LogitsFileWriter final {
public:
  bool Open(const std::string &path, const int32_t vocabulary_size,
            const std::vector<int32_t> &token_ids, std::string *const error_message);
  bool WriteRow(const int32_t window_index, const int32_t position, const int32_t target_token_id,
                const float *const logits, const int32_t vocabulary_size,
                std::string *const error_message);
  bool Close(const int32_t window_count, std::string *const error_message);

private:
  std::ofstream stream_;
  int32_t vocabulary_size_ = 0;
  int32_t row_count_ = 0;
  std::streampos counts_offset_ = 0;
  std::vector<uint16_t> fp16_scratch_;
};

// Streaming FP16 binary reader for reference logits files produced by LogitsFileWriter.
class LogitsFileReader final {
public:
  bool Open(const std::string &path, LogitsFileHeader *const header,
            std::string *const error_message);
  bool ReadNextRow(int32_t *const window_index, int32_t *const position,
                   int32_t *const target_token_id, std::vector<float> *const logits,
                   std::string *const error_message);

private:
  std::ifstream stream_;
  int32_t vocabulary_size_ = 0;
  int32_t total_rows_ = 0;
  int32_t rows_read_ = 0;
  std::vector<uint16_t> fp16_scratch_;
};

} // namespace inference
} // namespace omni_runtime

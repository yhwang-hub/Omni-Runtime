#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <unordered_map>
#include <vector>

#include "Omni-Runtime/inference/common/inference_define/inference_define.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {

class InferenceEvaluator final {
public:
  struct QualityReport final {
    bool is_valid_utf8 = false;
    bool has_repetition_loop = false;
    double word_f1_score = 0.0;
    double keyword_recall = 0.0;
    int32_t matched_keyword_count = 0;
    int32_t total_keyword_count = 0;
  };

  static std::filesystem::path RunfilePath(const std::string &relative_path) {
    const char *const root = std::getenv("TEST_SRCDIR");
    return root != nullptr && root[0] != '\0'
               ? std::filesystem::path(root) / "_main" / relative_path
               : std::filesystem::path(relative_path);
  }

  static bool ReadTextFile(const std::string &relative_path, std::string *const output) {
    OMNI_RETURN_VAL_IF(output == nullptr, false);
    std::ifstream stream(RunfilePath(relative_path), std::ios::binary);
    OMNI_RETURN_VAL_IF(!stream.good(), false);
    output->assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    return stream.good() || stream.eof();
  }

  static bool IsValidUtf8(const std::string &text) {
    size_t index = 0U;
    while (index < text.size()) {
      const uint8_t byte = static_cast<uint8_t>(text[index]);
      size_t continuation = 0U;
      if ((byte & 0x80U) == 0U) {
        continuation = 0U;
      } else if ((byte & 0xE0U) == 0xC0U) {
        continuation = 1U;
      } else if ((byte & 0xF0U) == 0xE0U) {
        continuation = 2U;
      } else if ((byte & 0xF8U) == 0xF0U) {
        continuation = 3U;
      } else {
        return false;
      }
      OMNI_RETURN_VAL_IF(index + continuation >= text.size(), false);
      for (size_t offset = 1U; offset <= continuation; ++offset) {
        const uint8_t next = static_cast<uint8_t>(text[index + offset]);
        OMNI_RETURN_VAL_IF((next & 0xC0U) != 0x80U, false);
      }
      index += continuation + 1U;
    }
    return true;
  }

  static bool HasRepetitionLoop(const std::vector<int32_t> &token_ids, const int32_t ngram_size,
                                const int32_t max_consecutive_repeats) {
    if (ngram_size <= 0 || max_consecutive_repeats <= 1 ||
        static_cast<int32_t>(token_ids.size()) < ngram_size * max_consecutive_repeats) {
      return false;
    }
    const int32_t total = static_cast<int32_t>(token_ids.size());
    for (int32_t start = 0; start + ngram_size * max_consecutive_repeats <= total; ++start) {
      int32_t repeat_count = 1;
      while (start + (repeat_count + 1) * ngram_size <= total) {
        bool is_match = true;
        for (int32_t offset = 0; offset < ngram_size; ++offset) {
          if (token_ids[static_cast<size_t>(start + offset)] !=
              token_ids[static_cast<size_t>(start + repeat_count * ngram_size + offset)]) {
            is_match = false;
            break;
          }
        }
        if (!is_match) {
          break;
        }
        ++repeat_count;
        if (repeat_count >= max_consecutive_repeats) {
          return true;
        }
      }
    }
    return false;
  }

  static bool Evaluate(const std::string &candidate_text, const std::vector<int32_t> &token_ids,
                       const std::string &reference_text,
                       const std::vector<std::string> &required_keywords,
                       QualityReport *const report) {
    OMNI_RETURN_VAL_IF(report == nullptr, false);
    *report = QualityReport{};
    report->is_valid_utf8 = IsValidUtf8(candidate_text);
    report->has_repetition_loop =
        HasRepetitionLoop(token_ids, 8, 4) || HasRepetitionLoop(token_ids, 16, 3);
    report->word_f1_score = ComputeWordF1(candidate_text, reference_text);
    const std::string lower_candidate = ToLowerAscii(candidate_text);
    report->total_keyword_count = static_cast<int32_t>(required_keywords.size());
    for (const std::string &keyword : required_keywords) {
      if (lower_candidate.find(ToLowerAscii(keyword)) != std::string::npos) {
        ++report->matched_keyword_count;
      }
    }
    report->keyword_recall =
        report->total_keyword_count > 0
            ? static_cast<double>(report->matched_keyword_count) / report->total_keyword_count
            : 1.0;
    return true;
  }

  static void PrintReport(const std::string &label, const GenerationResult &result,
                          const double wall_time_ms, const double model_weight_gb,
                          const QualityReport &quality) {
    const double effective_bw_gb_s =
        result.decode_time_ms > 0.0 && model_weight_gb > 0.0
            ? (model_weight_gb * result.decode_tokens_per_second())
            : 0.0;
    const double verify_time_ms = std::max(0.0, result.decode_time_ms - result.draft_time_ms);
    const double avg_draft_ms = result.speculative_step_count > 0
                                    ? result.draft_time_ms / result.speculative_step_count
                                    : 0.0;
    const double avg_verify_ms = result.speculative_step_count > 0
                                     ? verify_time_ms / result.speculative_step_count
                                     : 0.0;
    std::cout << std::fixed << std::setprecision(2) << "\n\n[" << label << "] Evaluation Report:\n"
              << "  Backend: " << result.backend_name << '\n'
              << "  VIT: " << result.vision_time_ms << " ms\n"
              << "  Prefill: " << result.prefill_token_count << " tokens, "
              << result.prefill_time_ms << " ms, " << result.prefill_tokens_per_second()
              << " tokens/s\n"
              << "  Decode: " << result.decode_token_count << " tokens, " << result.decode_time_ms
              << " ms, " << result.decode_tokens_per_second() << " tokens/s\n"
              << "  Speculative: steps=" << result.speculative_step_count
              << ", drafted=" << result.speculative_draft_count
              << ", accepted=" << result.speculative_accepted_count << " ("
              << (result.speculative_accept_rate() * 100.0) << "%), tau="
              << result.average_tokens_per_step() << " tok/step\n"
              << "  Latency Breakdown: draft=" << result.draft_time_ms << " ms (" << avg_draft_ms
              << " ms/step), verify=" << verify_time_ms << " ms (" << avg_verify_ms << " ms/step)\n"
              << "  Effective Bandwidth Equivalent: " << effective_bw_gb_s << " GB/s\n"
              << "  Wall Time: " << wall_time_ms << " ms, Total Generated: "
              << result.generated_token_ids.size() << " tokens\n"
              << "  Quality: UTF-8=" << (quality.is_valid_utf8 ? "OK" : "FAIL")
              << ", Loop=" << (quality.has_repetition_loop ? "DETECTED" : "NONE")
              << ", WordF1=" << quality.word_f1_score
              << ", KeywordRecall=" << quality.matched_keyword_count << "/"
              << quality.total_keyword_count << " (" << (quality.keyword_recall * 100.0)
              << "%)\n"
              << std::flush;
  }

private:
  static std::string ToLowerAscii(const std::string &text) {
    std::string lower;
    lower.reserve(text.size());
    for (const char ch : text) {
      lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return lower;
  }

  static std::vector<std::string> TokenizeWords(const std::string &text) {
    std::vector<std::string> words;
    std::string current;
    for (const char ch : text) {
      const unsigned char uch = static_cast<unsigned char>(ch);
      if (std::isalnum(uch) != 0) {
        current.push_back(static_cast<char>(std::tolower(uch)));
      } else if (!current.empty()) {
        words.push_back(current);
        current.clear();
      }
    }
    if (!current.empty()) {
      words.push_back(current);
    }
    return words;
  }

  static double ComputeWordF1(const std::string &candidate, const std::string &reference) {
    const std::vector<std::string> cand_words = TokenizeWords(candidate);
    const std::vector<std::string> ref_words = TokenizeWords(reference);
    if (cand_words.empty() || ref_words.empty()) {
      return 0.0;
    }
    std::unordered_map<std::string, int32_t> ref_counts;
    for (const std::string &word : ref_words) {
      ++ref_counts[word];
    }
    int32_t overlap = 0;
    for (const std::string &word : cand_words) {
      const auto it = ref_counts.find(word);
      if (it != ref_counts.end() && it->second > 0) {
        ++overlap;
        --it->second;
      }
    }
    if (overlap == 0) {
      return 0.0;
    }
    const double precision = static_cast<double>(overlap) / static_cast<double>(cand_words.size());
    const double recall = static_cast<double>(overlap) / static_cast<double>(ref_words.size());
    return 2.0 * precision * recall / (precision + recall);
  }
};

} // namespace inference
} // namespace omni_runtime

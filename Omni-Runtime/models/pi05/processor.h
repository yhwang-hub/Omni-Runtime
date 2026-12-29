#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "Omni-Runtime/inference/tokenizer/tokenizer.h"
#include "Omni-Runtime/models/pi05/config_define.h"

namespace omni_runtime {
namespace inference {
namespace pi05 {

class Pi05Processor final {
public:
  struct PreparedInputs final {
    // Concatenated active camera RGB images [active_cameras, image_size, image_size, 3].
    std::vector<uint8_t> batched_rgb_pixels;
    int32_t active_camera_count = 0;
    std::vector<int32_t> text_tokens;
    std::string formatted_prompt;
  };

  explicit Pi05Processor(const Pi05ModelConfig &config, const Tokenizer *const tokenizer,
                         const int32_t bos_token_id, const bool add_bos_token);

  bool Prepare(const Pi05ActionRequest &request, PreparedInputs *const outputs,
               std::string *const error_message) const;

  bool NormalizeState(const std::vector<float> &raw_state, std::vector<float> *const normalized,
                      std::string *const error_message) const;

  bool FormatPrompt(const std::string &raw_prompt, const std::vector<float> &normalized_state,
                    std::string *const formatted_prompt, std::string *const error_message) const;

  bool UnnormalizeActions(const std::vector<float> &raw_full_actions,
                          const bool enable_unnormalization, std::vector<float> *const full_actions,
                          std::vector<float> *const effective_actions,
                          std::string *const error_message) const;

private:
  bool ResizeWithPadRgb(const std::vector<uint8_t> &source_pixels,
                        const int32_t source_width_pixels, const int32_t source_height_pixels,
                        std::vector<uint8_t> *const target_pixels,
                        std::string *const error_message) const;

  const Pi05ModelConfig &config_;
  const Tokenizer *const tokenizer_;
  const int32_t bos_token_id_;
  const bool add_bos_token_;
};

} // namespace pi05
} // namespace inference
} // namespace omni_runtime

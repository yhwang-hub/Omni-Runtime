#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "Omni-Runtime/gguf_serializer/gguf_serializer.h"
#include "Omni-Runtime/inference/common/inference_define/inference_define.h"
#include "Omni-Runtime/inference/tokenizer/tokenizer.h"
#include "Omni-Runtime/models/alpamayo/config_define.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {

struct AlpamayoImageSpan final {
  int32_t token_offset = 0;
  int32_t token_count = 0;
  int32_t merged_grid_height = 0;
  int32_t merged_grid_width = 0;
};

struct AlpamayoPreparedPrompt final {
  std::vector<int32_t> tokens;
  std::vector<int32_t> positions;
  std::vector<AlpamayoImageSpan> image_spans;
  int32_t next_rope_position = 0;
  int32_t rope_delta = 0;
};

class AlpamayoProcessor final {
public:
  bool Init(const util::GGUFSerializer &serializer, const AlpamayoConfig &config);

  static bool SmartResize(const int32_t source_height_pixels, const int32_t source_width_pixels,
                          const int32_t factor, const int32_t min_pixels, const int32_t max_pixels,
                          int32_t *const resized_height_pixels,
                          int32_t *const resized_width_pixels);

  static std::string CameraDisplayName(const int32_t camera_id);

  bool PrepareGenerationPrompt(const GenerationRequest &request,
                               const std::vector<AlpamayoImageSpan> &image_grids,
                               const int32_t max_context_tokens,
                               AlpamayoPreparedPrompt *const prompt) const;

  bool PrepareTrajectoryPrompt(const AlpamayoTrajectoryRequest &request,
                               const std::vector<AlpamayoImageSpan> &image_grids,
                               const int32_t max_context_tokens,
                               AlpamayoPreparedPrompt *const prompt) const;

  const Tokenizer *tokenizer() const;
  const std::string &error_message() const;

private:
  bool BuildMultimodalPositions(const std::vector<int32_t> &tokens,
                                const std::vector<AlpamayoImageSpan> &image_grids,
                                AlpamayoPreparedPrompt *const prompt) const;
  bool SetError(const std::string &message) const;

  std::unique_ptr<Tokenizer> tokenizer_;
  AlpamayoConfig config_;
  mutable std::string error_message_;
};

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime

#pragma once

#include <string>
#include <vector>

#include "Omni-Runtime/gguf_serializer/gguf_serializer.h"
#include "Omni-Runtime/models/alpamayo/config_define.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {

class AlpamayoWeightSchema final {
public:
  bool Build(const util::GGUFSerializer &serializer);

  const AlpamayoConfig &model_config() const;
  const std::string &output_weight_name() const;
  const std::vector<AlpamayoWeightName> &weights() const;
  const std::string &error_message() const;

private:
  bool ParseMetadata(const util::GGUFSerializer &serializer, AlpamayoConfig *const config);
  bool BuildVisionWeights(const util::GGUFSerializer &serializer, const AlpamayoConfig &config);
  bool BuildTextWeights(const util::GGUFSerializer &serializer, const AlpamayoConfig &config);
  bool BuildExpertWeights(const util::GGUFSerializer &serializer, const AlpamayoConfig &config);
  bool RegisterAndValidate(const util::GGUFSerializer &serializer,
                           const AlpamayoWeightName &weight);
  bool SetError(const std::string &message);

  AlpamayoConfig model_config_;
  std::string output_weight_name_;
  std::vector<AlpamayoWeightName> weights_;
  std::string error_message_;
};

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime

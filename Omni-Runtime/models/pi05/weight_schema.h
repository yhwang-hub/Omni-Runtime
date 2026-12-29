#pragma once

#include <string>
#include <vector>

#include "Omni-Runtime/gguf_serializer/gguf_serializer.h"
#include "Omni-Runtime/models/pi05/config_define.h"

namespace omni_runtime {
namespace inference {
namespace pi05 {

class Pi05WeightSchema final {
public:
  struct TensorSpec final {
    std::string name;
    std::vector<uint64_t> dimensions;
    bool is_float32_on_device = false;
  };

  static bool ReadConfig(const util::GGUFSerializer &serializer, Pi05ModelConfig *const config,
                         std::string *const error_message);

  static bool BuildTensorSpecs(const Pi05ModelConfig &config,
                               std::vector<TensorSpec> *const specs,
                               std::string *const error_message);

  static bool ValidateTensors(const util::GGUFSerializer &serializer,
                              const std::vector<TensorSpec> &specs,
                              std::string *const error_message);
};

} // namespace pi05
} // namespace inference
} // namespace omni_runtime

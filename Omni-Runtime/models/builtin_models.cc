#include "Omni-Runtime/models/registry.h"

#include "Omni-Runtime/models/alpamayo/model.h"
#include "Omni-Runtime/models/pi05/model.h"
#include "Omni-Runtime/models/qwen3_5/model.h"
#include "Omni-Runtime/models/qwen3_vl/model.h"
#include "Omni-Runtime/models/qwen4/model.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {

bool RegisterBuiltinModels(ModelRegistry *const registry) {
  OMNI_RETURN_VAL_IF_LOG(registry == nullptr, false, ERROR, "Model registry is null");
  const ModelRegistry::Factory qwen_vl_factory = []() {
    return std::make_unique<qwen3_vl::Qwen3VLModel>();
  };
  const ModelRegistry::Factory qwen35 = []() { return std::make_unique<qwen3_5::Qwen35Model>(); };
  const ModelRegistry::Factory qwen4 = []() { return std::make_unique<qwen4::Qwen4Model>(); };
  const ModelRegistry::Factory alpamayo = []() {
    return std::make_unique<alpamayo::AlpamayoModel>();
  };
  const ModelRegistry::Factory pi05 = []() { return std::make_unique<pi05::Pi05Model>(); };
  OMNI_RETURN_VAL_IF(!registry->Register("qwen3_vl", qwen_vl_factory) ||
                         !registry->Register("qwen3vl", qwen_vl_factory) ||
                         !registry->Register("qwen3_8_nvfp4", qwen35) ||
                         !registry->Register("qwen3_8_fp8", qwen35) ||
                         !registry->Register("qwen3_5", qwen35) ||
                         !registry->Register("qwen35", qwen35) ||
                         !registry->Register("qwen4", qwen4) ||
                         !registry->Register("qwen4_35b_a3b_nvfp4", qwen4) ||
                         !registry->Register("qwen4-35b-A3B-nvfp4", qwen4) ||
                         !registry->Register("qwen4_35b_a3b_fp8", qwen4) ||
                         !registry->Register("qwen4-35b-A3B-fp8", qwen4) ||
                         !registry->Register("alpamayo", alpamayo) ||
                         !registry->Register("alpamayo2_edge", alpamayo) ||
                         !registry->Register("alpamayo2-edge", alpamayo) ||
                         !registry->Register("alpamayo2_super", alpamayo) ||
                         !registry->Register("alpamayo2-super", alpamayo) ||
                         !registry->Register("alpamayo1_5", alpamayo) ||
                         !registry->Register("alpamayo-1.5-10b", alpamayo) ||
                         !registry->Register("pi05", pi05) ||
                         !registry->Register("pi05-libero", pi05) ||
                         !registry->Register("pi05_libero", pi05) ||
                         !registry->Register("pi05_base", pi05) ||
                         !registry->Register("pi05-base", pi05) ||
                         !registry->Register("pi05_droid", pi05) ||
                         !registry->Register("pi05-droid", pi05) ||
                         !registry->Register("pi05_aloha", pi05) ||
                         !registry->Register("pi05-aloha", pi05),
                     false);
  return true;
}

} // namespace inference
} // namespace omni_runtime

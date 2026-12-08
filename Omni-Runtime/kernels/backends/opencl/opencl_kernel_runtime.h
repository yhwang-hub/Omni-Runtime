#pragma once

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/kernels/api/kernel_define.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

// Pure OpenCL operator template with zero CUDA header dependencies.
template <typename Operation> struct OpenCLOperator;

class OpenCLKernelRuntime final {
public:
  static api::DeviceCapabilities DefaultCapabilities() {
    api::DeviceCapabilities caps;
    caps.backend_kind = backend::BackendKind::kOpenCL;
    caps.has_fp16 = true;
    return caps;
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

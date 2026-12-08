#pragma once

#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

#define OMNI_DSPINE_OPENCL_UNSUPPORTED(OpType)                                                     \
  template <> struct OpenCLOperator<backend::OpType> final {                                       \
    static bool Make(const backend::OpType &, backend::OpenCLInvocation *const) {                  \
      LOG_ERROR(#OpType " is only supported on the CUDA backend");                                 \
      return false;                                                                                \
    }                                                                                              \
  };

OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineTapCopy)
OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineFillBlockIds)
OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineContextRopeCache)
OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineDraftAttention)
OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineBridgeNorm)
OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineBridgeGate)
OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineBridgeResidualNorm)
OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineTopkRefine)
OMNI_DSPINE_OPENCL_UNSUPPORTED(DSpineBuildTg)

#undef OMNI_DSPINE_OPENCL_UNSUPPORTED

} // namespace omni_runtime::kernels::runtime

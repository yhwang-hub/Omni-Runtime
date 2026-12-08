#include "Omni-Runtime/kernels/backends/opencl/opencl_register_helper.h"

#include "Omni-Runtime/kernels/ops/speculative/dflash2_kernel/dflash2_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/speculative/dspine_kernel/dspine_opencl_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace opencl_backend {

bool RegisterOpenCLSpeculativeOps() {
  using api::OpFamily;
  return RegisterTypedOpenCLOp<backend::DSpineTapCopy>("DSpineTapCopy", OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DSpineFillBlockIds>("DSpineFillBlockIds",
                                                            OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DSpineContextRopeCache>("DSpineContextRopeCache",
                                                                OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DSpineDraftAttention>("DSpineDraftAttention",
                                                              OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DSpineBridgeNorm>("DSpineBridgeNorm",
                                                          OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DSpineBridgeGate>("DSpineBridgeGate",
                                                          OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DSpineBridgeResidualNorm>("DSpineBridgeResidualNorm",
                                                                  OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DSpineTopkRefine>("DSpineTopkRefine",
                                                          OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DSpineBuildTg>("DSpineBuildTg", OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DFlashGroupedConv>("DFlashGroupedConv",
                                                           OpFamily::kSpeculative) &&
         RegisterTypedOpenCLOp<backend::DFlash2CandidateSelect>("DFlash2CandidateSelect",
                                                                OpFamily::kSpeculative);
}

} // namespace opencl_backend
} // namespace kernels
} // namespace omni_runtime

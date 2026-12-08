#include "Omni-Runtime/kernels/backends/cuda/cuda_register_helper.h"

#include "Omni-Runtime/kernels/ops/speculative/dflash2_kernel/dflash2_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/speculative/dspine_kernel/dspine_cuda_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {

bool RegisterCudaSpeculativeOps() {
  using api::OpFamily;
  return RegisterTypedCudaOp<backend::DSpineTapCopy>("DSpineTapCopy", OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DSpineFillBlockIds>("DSpineFillBlockIds",
                                                          OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DSpineContextRopeCache>("DSpineContextRopeCache",
                                                              OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DSpineDraftAttention>("DSpineDraftAttention",
                                                            OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DSpineBridgeNorm>("DSpineBridgeNorm",
                                                        OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DSpineBridgeGate>("DSpineBridgeGate",
                                                        OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DSpineBridgeResidualNorm>("DSpineBridgeResidualNorm",
                                                                OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DSpineTopkRefine>("DSpineTopkRefine",
                                                        OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DSpineBuildTg>("DSpineBuildTg", OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DFlashGroupedConv>("DFlashGroupedConv",
                                                         OpFamily::kSpeculative) &&
         RegisterTypedCudaOp<backend::DFlash2CandidateSelect>("DFlash2CandidateSelect",
                                                              OpFamily::kSpeculative);
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

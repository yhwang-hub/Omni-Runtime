#include "Omni-Runtime/kernels/backends/cuda/cuda_register_helper.h"

#include "Omni-Runtime/kernels/ops/ssm/delta_net_kernel/delta_net_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/ssm/ple_kernel/ple_cuda_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {

bool RegisterCudaSsmOps() {
  using api::OpFamily;
  return RegisterTypedCudaOp<backend::CausalConv1d>("CausalConv1d", OpFamily::kSsm) &&
         RegisterTypedCudaOp<backend::GatedDeltaNet>("GatedDeltaNet", OpFamily::kSsm) &&
         RegisterTypedCudaOp<backend::SigmoidGate>("SigmoidGate", OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::PartialMultiAxisRope>("PartialMultiAxisRope",
                                                            OpFamily::kPosition) &&
         RegisterTypedCudaOp<backend::PleNgramLookup>("PleNgramLookup", OpFamily::kSsm) &&
         RegisterTypedCudaOp<backend::PleGateValue>("PleGateValue", OpFamily::kSsm) &&
         RegisterTypedCudaOp<backend::DilatedCausalConv1dAdd>("DilatedCausalConv1dAdd",
                                                              OpFamily::kSsm);
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

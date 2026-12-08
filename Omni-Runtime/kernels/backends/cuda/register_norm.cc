#include "Omni-Runtime/kernels/backends/cuda/cuda_register_helper.h"

#include "Omni-Runtime/kernels/ops/norm/adarms_kernel/adarms_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/norm/hyper_connection_kernel/hyper_connection_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/norm/layernorm_kernel/layernorm_cuda_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {

bool RegisterCudaNormOps() {
  using api::OpFamily;
  return RegisterTypedCudaOp<backend::RmsNorm>("RmsNorm", OpFamily::kNormalization) &&
         RegisterTypedCudaOp<backend::ResidualRmsNorm>("ResidualRmsNorm",
                                                       OpFamily::kNormalization) &&
         RegisterTypedCudaOp<backend::LayerNorm>("LayerNorm", OpFamily::kNormalization) &&
         RegisterTypedCudaOp<backend::AdaRmsNorm>("AdaRmsNorm", OpFamily::kNormalization) &&
         RegisterTypedCudaOp<backend::HyperConnectionExpand>("HyperConnectionExpand",
                                                             OpFamily::kNormalization) &&
         RegisterTypedCudaOp<backend::GroupedRmsNorm>("GroupedRmsNorm",
                                                      OpFamily::kNormalization) &&
         RegisterTypedCudaOp<backend::HyperConnectionSiluScale>("HyperConnectionSiluScale",
                                                                OpFamily::kNormalization) &&
         RegisterTypedCudaOp<backend::HyperConnectionMixReduce>("HyperConnectionMixReduce",
                                                                OpFamily::kNormalization) &&
         RegisterTypedCudaOp<backend::HyperConnectionCombine>("HyperConnectionCombine",
                                                              OpFamily::kNormalization);
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

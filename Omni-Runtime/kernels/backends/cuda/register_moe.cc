#include "Omni-Runtime/kernels/backends/cuda/cuda_register_helper.h"

#include "Omni-Runtime/kernels/ops/moe/moe_kernel/moe_cuda_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {

bool RegisterCudaMoeOps() {
  using api::OpFamily;
  return RegisterTypedCudaOp<backend::MoeTopkRouter>("MoeTopkRouter", OpFamily::kMoe) &&
         RegisterTypedCudaOp<backend::MoeNvfp4Ffn>("MoeNvfp4Ffn", OpFamily::kMoe) &&
         RegisterTypedCudaOp<backend::SharedExpertGateAdd>("SharedExpertGateAdd", OpFamily::kMoe);
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

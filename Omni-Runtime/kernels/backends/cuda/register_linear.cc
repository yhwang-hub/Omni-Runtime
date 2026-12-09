#include "Omni-Runtime/kernels/api/kernel_registry.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_register_helper.h"

#include "Omni-Runtime/kernels/ops/linear/fp8_channel_kernel/fp8_channel_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/linear/fused_ffn_kernel/fused_ffn_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/linear/quantized_kernel/quantized_cuda_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {
namespace {

bool RegisterBackendManagedCudaOp(const std::string &op_name) {
  api::KernelDescriptor desc;
  desc.op_name = op_name;
  desc.op_family = api::OpFamily::kLinear;
  desc.backend_kind = backend::BackendKind::kCuda;
  desc.supported_dtypes = {backend::ScalarType::kFloat32, backend::ScalarType::kFloat16,
                           backend::ScalarType::kBFloat16};
  desc.is_graph_capture_safe = true;
  return api::KernelRegistry::Instance().Register(desc);
}

} // namespace

bool RegisterCudaLinearOps() {
  using api::OpFamily;
  return RegisterBackendManagedCudaOp("Linear") &&
         RegisterBackendManagedCudaOp("ParallelLinear") &&
         RegisterBackendManagedCudaOp("Fp8Linear") &&
         RegisterBackendManagedCudaOp("Fp8GemmLinear") &&
         RegisterTypedCudaOp<backend::Fp8ChannelLinear>("Fp8ChannelLinear", OpFamily::kLinear) &&
         RegisterTypedCudaOp<backend::QuantizedLinear>("QuantizedLinear", OpFamily::kLinear) &&
         RegisterTypedCudaOp<backend::QuantizeActivation>("QuantizeActivation",
                                                          OpFamily::kLinear) &&
         RegisterTypedCudaOp<backend::QuantizedEmbedding>("QuantizedEmbedding",
                                                          OpFamily::kMemory) &&
         RegisterTypedCudaOp<backend::FusedFfn>("FusedFfn", OpFamily::kLinear);
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

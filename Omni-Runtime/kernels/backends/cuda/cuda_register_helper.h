#pragma once

#include <string>
#include <variant>

#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_dispatch.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {

template <typename Operation>
bool RegisterTypedCudaOp(const std::string &op_name, const api::OpFamily op_family) {
  api::KernelDescriptor desc;
  desc.op_name = op_name;
  desc.op_family = op_family;
  desc.backend_kind = backend::BackendKind::kCuda;
  desc.supported_dtypes = {backend::ScalarType::kFloat32, backend::ScalarType::kFloat16,
                           backend::ScalarType::kBFloat16};
  desc.is_graph_capture_safe = true;
  const CudaDispatchFn fn = [](const backend::ScalarType type,
                               const backend::ComputeOperation &operation) -> bool {
    const auto &args = std::get<Operation>(operation);
    switch (type) {
    case backend::ScalarType::kFloat32:
      return runtime::CudaOperator<float, Operation>::Launch(args);
    case backend::ScalarType::kFloat16:
      return runtime::CudaOperator<backend::Float16, Operation>::Launch(args);
    case backend::ScalarType::kBFloat16:
      return runtime::CudaOperator<backend::BFloat16, Operation>::Launch(args);
    default:
      return false;
    }
  };
  return CudaDispatcher::RegisterHandler(VariantIndex<Operation>(), desc, fn);
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

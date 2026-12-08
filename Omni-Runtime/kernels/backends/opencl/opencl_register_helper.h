#pragma once

#include <string>
#include <variant>

#include "Omni-Runtime/kernels/backends/opencl/opencl_dispatch.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"
#include "Omni-Runtime/utils/logger.h"

namespace omni_runtime {
namespace kernels {
namespace opencl_backend {

template <typename Operation>
bool RegisterTypedOpenCLOp(const std::string &op_name, const api::OpFamily op_family) {
  api::KernelDescriptor desc;
  desc.op_name = op_name;
  desc.op_family = op_family;
  desc.backend_kind = backend::BackendKind::kOpenCL;
  desc.supported_dtypes = {backend::ScalarType::kFloat32, backend::ScalarType::kFloat16,
                           backend::ScalarType::kBFloat16};
  desc.is_graph_capture_safe = false;
  const OpenCLDispatchFn fn = [](const backend::ScalarType type,
                                 const backend::ComputeOperation &operation,
                                 backend::OpenCLExecutor *const executor) -> bool {
    OMNI_RETURN_VAL_IF(executor == nullptr, false);
    using Operator = runtime::OpenCLOperator<Operation>;
    backend::OpenCLInvocation invocation;
    invocation.type = type;
    invocation.has_nvidia_mma = executor->HasNvidiaMma();
    invocation.compute_unit_count = executor->compute_unit_count();
    OMNI_RETURN_VAL_IF(!Operator::Make(std::get<Operation>(operation), &invocation), false);
    if constexpr (requires { Operator::Run(invocation, executor); }) {
      return Operator::Run(invocation, executor);
    }
    return executor->Launch(invocation);
  };
  return OpenCLDispatcher::RegisterHandler(VariantIndex<Operation>(), desc, fn);
}

} // namespace opencl_backend
} // namespace kernels
} // namespace omni_runtime

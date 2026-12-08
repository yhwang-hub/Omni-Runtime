#include "Omni-Runtime/kernels/backends/cuda/cuda_dispatch.h"

#include <array>
#include <mutex>

#include "Omni-Runtime/kernels/api/kernel_registry.h"
#include "Omni-Runtime/utils/logger.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {
namespace {

std::array<CudaDispatchFn, CudaDispatcher::kOperationCount> &HandlerTable() {
  static std::array<CudaDispatchFn, CudaDispatcher::kOperationCount> table{};
  return table;
}

} // namespace

bool CudaDispatcher::RegisterHandler(const size_t op_index,
                                     const api::KernelDescriptor &descriptor,
                                     const CudaDispatchFn handler) {
  OMNI_RETURN_VAL_IF_LOG(op_index >= kOperationCount || handler == nullptr, false, ERROR,
                         "Invalid CUDA dispatcher handler registration for index=" << op_index);
  HandlerTable()[op_index] = handler;
  return api::KernelRegistry::Instance().Register(descriptor);
}

bool CudaDispatcher::EnsureRegistered() {
  static std::once_flag init_flag;
  static bool is_ok = false;
  std::call_once(init_flag, []() {
    is_ok = RegisterCudaAttentionOps() && RegisterCudaLinearOps() && RegisterCudaMoeOps() &&
            RegisterCudaNormOps() && RegisterCudaSsmOps() && RegisterCudaSpeculativeOps() &&
            RegisterCudaMiscOps();
  });
  return is_ok;
}

bool CudaDispatcher::Dispatch(const backend::ScalarType type,
                              const backend::ComputeOperation &operation) {
  OMNI_RETURN_VAL_IF(!EnsureRegistered(), false);
  const size_t op_index = operation.index();
  OMNI_RETURN_VAL_IF_LOG(op_index >= kOperationCount, false, ERROR,
                         "Out-of-range ComputeOperation index: " << op_index);
  const CudaDispatchFn handler = HandlerTable()[op_index];
  OMNI_RETURN_VAL_IF_LOG(handler == nullptr, false, ERROR,
                         "No CUDA operator registered for index: " << op_index);
  return handler(type, operation);
}

bool CudaDispatcher::IsRegistered(const size_t op_index) {
  OMNI_RETURN_VAL_IF(!EnsureRegistered() || op_index >= kOperationCount, false);
  return HandlerTable()[op_index] != nullptr;
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

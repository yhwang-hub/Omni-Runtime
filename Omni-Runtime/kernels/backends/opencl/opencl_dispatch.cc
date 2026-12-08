#include "Omni-Runtime/kernels/backends/opencl/opencl_dispatch.h"

#include <array>
#include <mutex>

#include "Omni-Runtime/kernels/api/kernel_registry.h"
#include "Omni-Runtime/kernels/ops/linear/matmul_kernel/matmul_opencl_runtime.h"
#include "Omni-Runtime/utils/logger.h"

namespace omni_runtime {
namespace kernels {
namespace opencl_backend {
namespace {

std::array<OpenCLDispatchFn, OpenCLDispatcher::kOperationCount> &HandlerTable() {
  static std::array<OpenCLDispatchFn, OpenCLDispatcher::kOperationCount> table{};
  return table;
}

} // namespace

bool OpenCLDispatcher::RegisterHandler(const size_t op_index,
                                       const api::KernelDescriptor &descriptor,
                                       const OpenCLDispatchFn handler) {
  OMNI_RETURN_VAL_IF_LOG(op_index >= kOperationCount || handler == nullptr, false, ERROR,
                         "Invalid OpenCL dispatcher handler registration for index=" << op_index);
  HandlerTable()[op_index] = handler;
  return api::KernelRegistry::Instance().Register(descriptor);
}

bool OpenCLDispatcher::EnsureRegistered() {
  static std::once_flag init_flag;
  static bool is_ok = false;
  std::call_once(init_flag, []() {
    is_ok = RegisterOpenCLAttentionLinearOps() && RegisterOpenCLMoeNormSsmOps() &&
            RegisterOpenCLSpeculativeOps() && RegisterOpenCLMiscOps();
  });
  return is_ok;
}

bool OpenCLDispatcher::Dispatch(const backend::ScalarType type,
                                const backend::ComputeOperation &operation,
                                backend::OpenCLExecutor *const executor) {
  OMNI_RETURN_VAL_IF(executor == nullptr || !EnsureRegistered(), false);
  const size_t op_index = operation.index();
  OMNI_RETURN_VAL_IF_LOG(op_index >= kOperationCount, false, ERROR,
                         "Out-of-range ComputeOperation index: " << op_index);
  const OpenCLDispatchFn handler = HandlerTable()[op_index];
  OMNI_RETURN_VAL_IF_LOG(handler == nullptr, false, ERROR,
                         "No OpenCL operator registered for index: " << op_index);
  return handler(type, operation, executor);
}

bool OpenCLDispatcher::MakeLinearInvocation(const backend::Linear &args,
                                            backend::OpenCLInvocation *const call) {
  OMNI_RETURN_VAL_IF(call == nullptr, false);
  return runtime::OpenCLOperator<backend::Linear>::Make(args, call);
}

bool OpenCLDispatcher::MakeParallelLinearInvocation(const backend::ParallelLinear &args,
                                                    backend::OpenCLInvocation *const call) {
  OMNI_RETURN_VAL_IF(call == nullptr, false);
  return runtime::OpenCLOperator<backend::ParallelLinear>::Make(args, call);
}

} // namespace opencl_backend
} // namespace kernels
} // namespace omni_runtime

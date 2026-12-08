#pragma once

#include <cstddef>
#include <type_traits>
#include <variant>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/opencl_jit/executor.h"
#include "Omni-Runtime/kernels/api/kernel_define.h"

namespace omni_runtime {
namespace kernels {
namespace opencl_backend {

using OpenCLDispatchFn = bool (*)(const backend::ScalarType type,
                                  const backend::ComputeOperation &operation,
                                  backend::OpenCLExecutor *const executor);

class OpenCLDispatcher final {
public:
  static constexpr size_t kOperationCount = std::variant_size_v<backend::ComputeOperation>;

  static bool RegisterHandler(const size_t op_index, const api::KernelDescriptor &descriptor,
                              const OpenCLDispatchFn handler);
  static bool EnsureRegistered();
  static bool Dispatch(const backend::ScalarType type, const backend::ComputeOperation &operation,
                       backend::OpenCLExecutor *const executor);
  static bool MakeLinearInvocation(const backend::Linear &args,
                                   backend::OpenCLInvocation *const call);
  static bool MakeParallelLinearInvocation(const backend::ParallelLinear &args,
                                           backend::OpenCLInvocation *const call);
};

template <typename Operation>
constexpr size_t VariantIndex() {
  return []<size_t... Indices>(std::index_sequence<Indices...>) {
    size_t result = OpenCLDispatcher::kOperationCount;
    ((std::is_same_v<std::variant_alternative_t<Indices, backend::ComputeOperation>, Operation>
          ? (result = Indices, true)
          : false) ||
     ...);
    return result;
  }(std::make_index_sequence<OpenCLDispatcher::kOperationCount>{});
}

bool RegisterOpenCLAttentionLinearOps();
bool RegisterOpenCLMoeNormSsmOps();
bool RegisterOpenCLSpeculativeOps();
bool RegisterOpenCLMiscOps();

} // namespace opencl_backend
} // namespace kernels
} // namespace omni_runtime

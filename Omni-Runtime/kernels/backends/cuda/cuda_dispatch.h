#pragma once

#include <cstddef>
#include <string>
#include <type_traits>
#include <variant>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/kernels/api/kernel_define.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {

using CudaDispatchFn = bool (*)(const backend::ScalarType type,
                                const backend::ComputeOperation &operation);

class CudaDispatcher final {
public:
  static constexpr size_t kOperationCount = std::variant_size_v<backend::ComputeOperation>;

  static bool RegisterHandler(const size_t op_index, const api::KernelDescriptor &descriptor,
                              const CudaDispatchFn handler);
  static bool EnsureRegistered();
  static bool Dispatch(const backend::ScalarType type, const backend::ComputeOperation &operation);
  static bool IsRegistered(const size_t op_index);
};

template <typename Operation>
constexpr size_t VariantIndex() {
  return []<size_t... Indices>(std::index_sequence<Indices...>) {
    size_t result = CudaDispatcher::kOperationCount;
    ((std::is_same_v<std::variant_alternative_t<Indices, backend::ComputeOperation>, Operation>
          ? (result = Indices, true)
          : false) ||
     ...);
    return result;
  }(std::make_index_sequence<CudaDispatcher::kOperationCount>{});
}

// Per-family registration entry points (compiled in separate translation units).
bool RegisterCudaAttentionOps();
bool RegisterCudaLinearOps();
bool RegisterCudaMoeOps();
bool RegisterCudaNormOps();
bool RegisterCudaSsmOps();
bool RegisterCudaSpeculativeOps();
bool RegisterCudaMiscOps();

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

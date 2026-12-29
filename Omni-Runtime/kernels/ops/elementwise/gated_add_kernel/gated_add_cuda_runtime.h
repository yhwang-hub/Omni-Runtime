#pragma once

#include "Omni-Runtime/backend/backend_define.h"

#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"
#include "Omni-Runtime/backend/backend_compute_define.h"

#include <algorithm>

#include <cstdint>
#include <string>

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> class GatedAddKernelRuntime final {
public:
  struct Args final {
    backend::KernelLaunchConfig options;
    const void *const lhs;
    const void *const rhs;
    const void *const gate;
    uint64_t element_count;
    int32_t hidden_size;
    void *const output;
  };

  static bool CompileAndLaunch(const std::string &tag, const Args &args) {
    OMNI_RETURN_VAL_IF(args.lhs == nullptr || args.rhs == nullptr || args.gate == nullptr ||
                           args.output == nullptr,
                       false);
    return CudaKernelRuntime::CompileAndLaunch(
        tag,
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/elementwise/gated_add_kernel/gated_add_kernel.cuh",
            "omni_runtime::kernels::gated_add_kernel::GatedAddImpl"),
        args.options, static_cast<const T *>(args.lhs), static_cast<const T *>(args.rhs),
        static_cast<const T *>(args.gate), args.element_count, args.hidden_size,
        static_cast<T *>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::GatedAdd> final {
  static bool Launch(const backend::GatedAdd &args) {
    OMNI_RETURN_VAL_IF_LOG(args.element_count == 0U || args.hidden_size <= 0 ||
                               !backend::HasElements(args.lhs, args.element_count, sizeof(T)) ||
                               !backend::HasElements(args.rhs, args.element_count, sizeof(T)) ||
                               !backend::HasElements(args.gate, args.hidden_size, sizeof(T)) ||
                               !backend::HasElements(args.output, args.element_count, sizeof(T)),
                           false, ERROR, "Invalid CUDA gated addition operation");
    const void *const lhs_ptr = backend::cuda_internal::CudaAddress<void>(args.lhs);
    const void *const rhs_ptr = backend::cuda_internal::CudaAddress<void>(args.rhs);
    const void *const gate_ptr = backend::cuda_internal::CudaAddress<void>(args.gate);
    void *const out_ptr = backend::cuda_internal::CudaAddress<void>(args.output);
    constexpr int32_t kElemsPerVec = static_cast<int32_t>(16U / sizeof(T));
    const bool is_row_vec = (args.hidden_size % kElemsPerVec == 0) &&
                            (args.element_count % static_cast<uint64_t>(args.hidden_size) == 0U) &&
                            (reinterpret_cast<uintptr_t>(lhs_ptr) % 16U == 0U) &&
                            (reinterpret_cast<uintptr_t>(rhs_ptr) % 16U == 0U) &&
                            (reinterpret_cast<uintptr_t>(gate_ptr) % 16U == 0U) &&
                            (reinterpret_cast<uintptr_t>(out_ptr) % 16U == 0U);
    if (is_row_vec) {
      const int32_t rows = static_cast<int32_t>(args.element_count / args.hidden_size);
      const uint32_t threads = static_cast<uint32_t>(
          std::min<int32_t>(256, std::max<int32_t>(32, args.hidden_size / kElemsPerVec)));
      return CudaKernelRuntime::CompileAndLaunch(
          "backend_GatedAdd_vec128",
          CudaKernelRuntime::MakeKernelSource<T>(
              "kernels/ops/elementwise/gated_add_kernel/gated_add_kernel.cuh",
              "omni_runtime::kernels::gated_add_kernel::GatedAddRowVecImpl"),
          {.grid_dim = {static_cast<uint32_t>(rows), 1U, 1U},
           .block_dim = {threads, 1U, 1U},
           .shared_memory_bytes = 0},
          static_cast<const T *>(lhs_ptr), static_cast<const T *>(rhs_ptr),
          static_cast<const T *>(gate_ptr), rows, args.hidden_size, static_cast<T *>(out_ptr));
    }
    const uint32_t groups =
        static_cast<uint32_t>(std::min<uint64_t>((args.element_count - 1U) / 256U + 1U, 65535U));
    return GatedAddKernelRuntime<T>::CompileAndLaunch(
        "backend_GatedAdd", {.options = {.grid_dim = {groups, 1U, 1U},
                                         .block_dim = {256U, 1U, 1U},
                                         .shared_memory_bytes = 0},
                             .lhs = lhs_ptr,
                             .rhs = rhs_ptr,
                             .gate = gate_ptr,
                             .element_count = args.element_count,
                             .hidden_size = args.hidden_size,
                             .output = out_ptr});
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

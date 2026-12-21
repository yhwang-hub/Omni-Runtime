#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> class Relu2KernelRuntime final {
public:
  struct Args final {
    backend::KernelLaunchConfig options;
    const void *const input;
    uint64_t element_count;
    void *const output;
  };

  static bool CompileAndLaunch(const std::string &tag, const Args &args) {
    OMNI_RETURN_VAL_IF(args.input == nullptr || args.output == nullptr, false);
    const bool is_aligned = (reinterpret_cast<uintptr_t>(args.input) % 16U == 0U) &&
                            (reinterpret_cast<uintptr_t>(args.output) % 16U == 0U) &&
                            args.element_count >= (16U / sizeof(T));
    const char *const entry = is_aligned
                                  ? "omni_runtime::kernels::relu2_kernel::Relu2VectorizedImpl"
                                  : "omni_runtime::kernels::relu2_kernel::Relu2Impl";
    return CudaKernelRuntime::CompileAndLaunch(
        is_aligned ? tag + "_vec128" : tag,
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/elementwise/relu2_kernel/relu2_kernel.cuh", entry),
        args.options, static_cast<const T *>(args.input), args.element_count,
        static_cast<T *>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::Relu2> final {
  static bool Launch(const backend::Relu2 &args) {
    OMNI_RETURN_VAL_IF_LOG(args.element_count == 0U ||
                               !backend::HasElements(args.input, args.element_count, sizeof(T)) ||
                               !backend::HasElements(args.output, args.element_count, sizeof(T)),
                           false, ERROR, "Invalid CUDA ReLU^2 operation");
    const void *const input_ptr = backend::cuda_internal::CudaAddress<void>(args.input);
    void *const output_ptr = backend::cuda_internal::CudaAddress<void>(args.output);
    const uint64_t elements_per_thread =
        ((reinterpret_cast<uintptr_t>(input_ptr) % 16U == 0U) &&
         (reinterpret_cast<uintptr_t>(output_ptr) % 16U == 0U) &&
         args.element_count >= (16U / sizeof(T)))
            ? (16U / sizeof(T))
            : 1U;
    const uint64_t work_items = (args.element_count + elements_per_thread - 1U) / elements_per_thread;
    const uint32_t groups =
        static_cast<uint32_t>(std::min<uint64_t>((work_items + 255U) / 256U, 65535U));
    return Relu2KernelRuntime<T>::CompileAndLaunch(
        "backend_Relu2", {.options = {.grid_dim = {groups, 1U, 1U},
                                      .block_dim = {256U, 1U, 1U},
                                      .shared_memory_bytes = 0},
                          .input = input_ptr,
                          .element_count = args.element_count,
                          .output = output_ptr});
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

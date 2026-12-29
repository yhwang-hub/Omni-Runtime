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

template <typename T> class GeGLUKernelRuntime final {
public:
  struct Args final {
    backend::KernelLaunchConfig options;
    const void *const gate;
    const void *const up;
    uint64_t element_count;
    void *const output;
  };

  static bool CompileAndLaunch(const std::string &tag, const Args &args) {
    OMNI_RETURN_VAL_IF(args.gate == nullptr || args.up == nullptr || args.output == nullptr, false);
    const bool is_aligned = (reinterpret_cast<uintptr_t>(args.gate) % 16U == 0U) &&
                            (reinterpret_cast<uintptr_t>(args.up) % 16U == 0U) &&
                            (reinterpret_cast<uintptr_t>(args.output) % 16U == 0U) &&
                            args.element_count >= (16U / sizeof(T));
    const char *const entry = is_aligned
                                  ? "omni_runtime::kernels::geglu_kernel::GegluVectorizedImpl"
                                  : "omni_runtime::kernels::geglu_kernel::GegluImpl";
    return CudaKernelRuntime::CompileAndLaunch(
        is_aligned ? tag + "_vec128" : tag,
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/elementwise/geglu_kernel/geglu_kernel.cuh", entry),
        args.options, static_cast<const T *>(args.gate), static_cast<const T *>(args.up),
        args.element_count, static_cast<T *>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::GeGLU> final {
  static bool Launch(const backend::GeGLU &args) {
    OMNI_RETURN_VAL_IF_LOG(args.element_count == 0U ||
                               !backend::HasElements(args.gate, args.element_count, sizeof(T)) ||
                               !backend::HasElements(args.up, args.element_count, sizeof(T)) ||
                               !backend::HasElements(args.output, args.element_count, sizeof(T)),
                           false, ERROR, "Invalid CUDA GeGLU operation");
    const void *const gate_ptr = backend::cuda_internal::CudaAddress<void>(args.gate);
    const void *const up_ptr = backend::cuda_internal::CudaAddress<void>(args.up);
    void *const output_ptr = backend::cuda_internal::CudaAddress<void>(args.output);
    const uint64_t elements_per_thread =
        ((reinterpret_cast<uintptr_t>(gate_ptr) % 16U == 0U) &&
         (reinterpret_cast<uintptr_t>(up_ptr) % 16U == 0U) &&
         (reinterpret_cast<uintptr_t>(output_ptr) % 16U == 0U) &&
         args.element_count >= (16U / sizeof(T)))
            ? (16U / sizeof(T))
            : 1U;
    const uint64_t work_items = (args.element_count + elements_per_thread - 1U) / elements_per_thread;
    const uint32_t groups =
        static_cast<uint32_t>(std::min<uint64_t>((work_items + 255U) / 256U, 65535U));
    return GeGLUKernelRuntime<T>::CompileAndLaunch(
        "backend_GeGLU", {.options = {.grid_dim = {groups, 1U, 1U},
                                      .block_dim = {256U, 1U, 1U},
                                      .shared_memory_bytes = 0},
                          .gate = gate_ptr,
                          .up = up_ptr,
                          .element_count = args.element_count,
                          .output = output_ptr});
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

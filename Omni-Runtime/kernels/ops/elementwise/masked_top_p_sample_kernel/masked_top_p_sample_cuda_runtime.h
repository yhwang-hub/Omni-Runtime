#pragma once

#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> struct CudaOperator<T, backend::MaskedTopPSample> final {
  static bool Launch(const backend::MaskedTopPSample &args) {
    OMNI_RETURN_VAL_IF_LOG(
        args.rows <= 0 || args.columns <= 0 ||
            !backend::HasElements(args.logits,
                                  static_cast<uint64_t>(args.rows) * args.columns, sizeof(T)) ||
            !backend::HasElements(args.sampling_params, 2U, sizeof(float)) ||
            !backend::HasElements(args.seed_buffer, 1U, sizeof(uint64_t)) ||
            !backend::HasElements(args.output, static_cast<uint64_t>(args.rows), sizeof(int32_t)),
        false, ERROR, "Invalid CUDA MaskedTopPSample arguments");
    const uint8_t *const present_ptr =
        args.present_tokens.IsValid()
            ? backend::cuda_internal::CudaAddress<const uint8_t>(args.present_tokens)
            : nullptr;
    const int32_t *const draft_ptr =
        args.draft_tokens.IsValid()
            ? backend::cuda_internal::CudaAddress<const int32_t>(args.draft_tokens)
            : nullptr;
    OMNI_RETURN_VAL_IF_LOG(
        (present_ptr != nullptr &&
         !backend::HasElements(args.present_tokens, static_cast<uint64_t>(args.columns),
                               sizeof(uint8_t))) ||
            (draft_ptr != nullptr &&
             !backend::HasElements(args.draft_tokens, static_cast<uint64_t>(args.rows),
                                   sizeof(int32_t))),
        false, ERROR, "Invalid CUDA MaskedTopPSample optional buffer arguments");
    int32_t *const suffix_step_ptr =
        args.suffix_step.IsValid() ? backend::cuda_internal::CudaAddress<int32_t>(args.suffix_step)
                                   : nullptr;
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "backend_MaskedTopPSample",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_kernel.cuh",
                "omni_runtime::kernels::masked_top_p_sample_kernel::MaskedTopPSampleImpl"),
            {.grid_dim = {static_cast<uint32_t>(args.rows), 1U, 1U},
             .block_dim = {256U, 1U, 1U},
             .shared_memory_bytes = 0},
            backend::cuda_internal::CudaAddress<const T>(args.logits), args.rows, args.columns,
            args.masked_eos_id, args.mask_start_0, args.mask_end_0, args.mask_start_1,
            args.mask_end_1,
            backend::cuda_internal::CudaAddress<const float>(args.sampling_params),
            backend::cuda_internal::CudaAddress<const uint64_t>(args.seed_buffer),
            static_cast<const int32_t *>(suffix_step_ptr),
            backend::cuda_internal::CudaAddress<int32_t>(args.positions), args.top_k,
            args.presence_penalty, present_ptr, draft_ptr,
            backend::cuda_internal::CudaAddress<int32_t>(args.output)),
        false);
    if (suffix_step_ptr != nullptr) {
      return CudaKernelRuntime::CompileAndLaunch(
          "backend_AdvanceSamplingStep",
          CudaKernelRuntime::MakeKernelSource<T>(
              "kernels/ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_kernel.cuh",
              "omni_runtime::kernels::masked_top_p_sample_kernel::AdvanceSamplingStepImpl"),
          {.grid_dim = {1U, 1U, 1U}, .block_dim = {1U, 1U, 1U}, .shared_memory_bytes = 0},
          suffix_step_ptr);
    }
    return true;
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

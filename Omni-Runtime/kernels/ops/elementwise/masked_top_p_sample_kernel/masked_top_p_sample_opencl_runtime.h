#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::MaskedTopPSample> final {
  static bool Make(const backend::MaskedTopPSample &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    OMNI_RETURN_VAL_IF_LOG(
        args.rows <= 0 || args.columns <= 0 ||
            !backend::HasElements(args.logits, static_cast<uint64_t>(args.rows) * args.columns,
                                  bytes) ||
            !backend::HasElements(args.sampling_params, 2U, sizeof(float)) ||
            !backend::HasElements(args.seed_buffer, 1U, sizeof(uint64_t)) ||
            !backend::HasElements(args.output, static_cast<uint64_t>(args.rows), sizeof(int32_t)),
        false, ERROR, "Invalid OpenCL MaskedTopPSample arguments");
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_kernel.cl",
            "MaskedTopPSample", static_cast<uint64_t>(args.rows), 1U, call),
        false);
    const int32_t has_step = args.suffix_step.IsValid() ? 1 : 0;
    const int32_t has_pos = args.positions.IsValid() ? 1 : 0;
    const int32_t has_present = args.present_tokens.IsValid() ? 1 : 0;
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::BindOpenCLArguments(
            std::forward_as_tuple(args.logits, args.rows, args.columns, args.masked_eos_id,
                                  args.mask_start_0, args.mask_end_0, args.mask_start_1,
                                  args.mask_end_1, args.sampling_params, args.seed_buffer,
                                  args.suffix_step, args.positions, has_step, has_pos,
                                  args.presence_penalty, args.present_tokens, has_present,
                                  args.output),
            call),
        false);
    return true;
  }
};

} // namespace omni_runtime::kernels::runtime

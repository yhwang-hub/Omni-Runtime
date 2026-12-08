#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::DFlashGroupedConv> final {
  static bool Make(const backend::DFlashGroupedConv &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t io_count = static_cast<uint64_t>(args.block_size) * args.hidden_size;
    const int32_t num_groups = args.group_size > 0 ? args.hidden_size / args.group_size : 0;
    const uint64_t coeff_count =
        static_cast<uint64_t>(args.block_size) * 2U * args.taps * num_groups;
    const uint64_t base_count = 2ULL * args.taps * args.hidden_size;
    OMNI_RETURN_VAL_IF_LOG(
        args.block_size <= 0 || args.hidden_size <= 0 || args.group_size <= 0 ||
            args.hidden_size % args.group_size != 0 || args.taps <= 0 ||
            (args.side != 0 && args.side != 1) ||
            !backend::HasElements(args.input, io_count, bytes) ||
            !backend::HasElements(args.coeff, coeff_count, bytes) ||
            !backend::HasElements(args.base_kernel, base_count, sizeof(float)) ||
            !backend::HasElements(args.output, io_count, bytes),
        false, ERROR, "Invalid OpenCL DFlashGroupedConv operation");
    constexpr uint32_t kLocal = 256U;
    const uint32_t groups = static_cast<uint32_t>((io_count + kLocal - 1U) / kLocal);
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/speculative/dflash2_kernel/dflash2_kernel.cl", "DFlashGroupedConv", groups, kLocal,
                           call),
                       false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.input, args.coeff, args.base_kernel, args.block_size,
                              args.hidden_size, args.group_size, args.taps, args.side, args.output),
        call);
  }
};

template <> struct OpenCLOperator<backend::DFlash2CandidateSelect> final {
  static bool Make(const backend::DFlash2CandidateSelect &args,
                   backend::OpenCLInvocation *const call) {
    (void)args;
    (void)call;
    return false;
  }
};

} // namespace omni_runtime::kernels::runtime

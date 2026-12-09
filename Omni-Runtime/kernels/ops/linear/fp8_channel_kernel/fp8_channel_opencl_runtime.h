#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <> struct OpenCLOperator<backend::Fp8ChannelLinear> final {
  static bool Make(const backend::Fp8ChannelLinear &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    OMNI_RETURN_VAL_IF_LOG(
        args.rows <= 0 || args.inner <= 0 || args.columns <= 0 ||
            !backend::HasElements(args.input, static_cast<uint64_t>(args.rows) * args.inner,
                                  bytes) ||
            !backend::HasElements(args.weight, static_cast<uint64_t>(args.columns) * args.inner,
                                  sizeof(uint8_t)) ||
            !backend::HasElements(args.weight_scales, static_cast<uint64_t>(args.columns),
                                  sizeof(float)) ||
            !backend::HasElements(args.output, static_cast<uint64_t>(args.rows) * args.columns,
                                  bytes),
        false, ERROR, "Invalid OpenCL Fp8ChannelLinear operation");
    constexpr uint32_t kLocal = 256U;
    const uint64_t total = static_cast<uint64_t>(args.rows) * args.columns;
    const uint32_t groups = static_cast<uint32_t>((total + kLocal - 1ULL) / kLocal);
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/linear/fp8_channel_kernel/fp8_channel_kernel.cl",
                           "Fp8ChannelLinear", groups, kLocal, call),
                       false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.input, args.weight, args.weight_scales, args.rows, args.inner,
                              args.columns, args.output),
        call);
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_runtime_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <> struct OpenCLOperator<backend::Fp8GemmLinear> final {
  static bool Make(const backend::Fp8GemmLinear &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF_LOG(call == nullptr, false, ERROR, "FP8 GEMM invocation output is null");
    OMNI_RETURN_VAL_IF_LOG(!ValidateFp8Gemm(args, backend::ElementBytes(call->type)), false, ERROR,
                           "Invalid FP8 GEMM buffers or dimensions");
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/linear/fp8_kernel/fp8_kernel.cl", "Fp8Linear",
                           (static_cast<uint64_t>(args.rows) * args.columns + 63U) / 64U, 64U,
                           call),
                       false);
    const int32_t block_reduction_groups = 1;
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.input, args.weight, args.weight_scales, args.rows, args.inner,
                              args.columns, block_reduction_groups, args.output),
        call);
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

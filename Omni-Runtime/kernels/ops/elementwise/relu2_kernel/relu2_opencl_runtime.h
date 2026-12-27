#pragma once

#include <algorithm>
#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::Relu2> final {
  static bool Make(const backend::Relu2 &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    OMNI_RETURN_VAL_IF_LOG(args.element_count == 0U ||
                               !backend::HasElements(args.input, args.element_count, bytes) ||
                               !backend::HasElements(args.output, args.element_count, bytes),
                           false, ERROR, "Invalid OpenCL ReLU^2 operation");
    const uint64_t groups = std::min<uint64_t>((args.element_count + 255U) / 256U, 65535U);
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/elementwise/relu2_kernel/relu2_kernel.cl", "Relu2", groups, 256U,
                           call),
                       false);
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::BindOpenCLArguments(
                           std::forward_as_tuple(args.input, args.element_count, args.output),
                           call),
                       false);
    return true;
  }
};

} // namespace omni_runtime::kernels::runtime

#pragma once

#include <cmath>
#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::HyperConnectionExpand> final {
  static bool Make(const backend::HyperConnectionExpand &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t in_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t out_count = in_count * static_cast<uint64_t>(args.hc_count);
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hc_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.input, in_count, bytes) ||
                               !backend::HasElements(args.output, out_count, bytes),
                           false, ERROR, "Invalid OpenCL HyperConnectionExpand operation");
    constexpr uint32_t kLocal = 256U;
    const uint32_t groups = static_cast<uint32_t>((out_count + kLocal - 1U) / kLocal);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/norm/hyper_connection_kernel/hyper_connection_kernel.cl", "HyperConnectionExpand", groups,
            kLocal, call),
        false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.input, args.token_count, args.hc_count, args.hidden_size,
                              args.output),
        call);
  }
};

template <> struct OpenCLOperator<backend::GroupedRmsNorm> final {
  static bool Make(const backend::GroupedRmsNorm &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t total =
        static_cast<uint64_t>(args.rows) * args.groups * static_cast<uint64_t>(args.group_size);
    const uint64_t weight_count = static_cast<uint64_t>(args.groups) * args.group_size;
    OMNI_RETURN_VAL_IF_LOG(
        args.rows <= 0 || args.groups <= 0 || args.group_size <= 0 || !std::isfinite(args.epsilon) ||
            args.epsilon <= 0.0F || !backend::HasElements(args.input, total, bytes) ||
            !backend::HasElements(args.weight, weight_count, sizeof(float)) ||
            !backend::HasElements(args.output, total, bytes),
        false, ERROR, "Invalid OpenCL GroupedRmsNorm operation");
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/norm/hyper_connection_kernel/hyper_connection_kernel.cl", "GroupedRmsNorm",
            static_cast<uint32_t>(args.rows * args.groups), 256U, call),
        false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.input, args.weight, args.rows, args.groups, args.group_size,
                              args.epsilon, args.output),
        call);
  }
};

template <> struct OpenCLOperator<backend::HyperConnectionSiluScale> final {
  static bool Make(const backend::HyperConnectionSiluScale &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    OMNI_RETURN_VAL_IF_LOG(args.element_count == 0U || !std::isfinite(args.scale_factor) ||
                               !backend::HasElements(args.input, args.element_count, bytes) ||
                               !backend::HasElements(args.output, args.element_count, bytes),
                           false, ERROR, "Invalid OpenCL HyperConnectionSiluScale operation");
    constexpr uint32_t kLocal = 256U;
    const uint32_t groups = static_cast<uint32_t>((args.element_count + kLocal - 1U) / kLocal);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/norm/hyper_connection_kernel/hyper_connection_kernel.cl", "HyperConnectionSiluScale",
            groups, kLocal, call),
        false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.input, args.element_count, args.scale_factor, args.output),
        call);
  }
};

template <> struct OpenCLOperator<backend::HyperConnectionMixReduce> final {
  static bool Make(const backend::HyperConnectionMixReduce &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t out_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t in_count = out_count * static_cast<uint64_t>(args.hc_count);
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hc_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.normed, in_count, bytes) ||
                               !backend::HasElements(args.weights, in_count, bytes) ||
                               !backend::HasElements(args.output, out_count, bytes),
                           false, ERROR, "Invalid OpenCL HyperConnectionMixReduce operation");
    constexpr uint32_t kLocal = 256U;
    const uint32_t groups = static_cast<uint32_t>((out_count + kLocal - 1U) / kLocal);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/norm/hyper_connection_kernel/hyper_connection_kernel.cl", "HyperConnectionMixReduce",
            groups, kLocal, call),
        false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.normed, args.weights, args.token_count, args.hc_count,
                              args.hidden_size, args.output),
        call);
  }
};

template <> struct OpenCLOperator<backend::HyperConnectionCombine> final {
  static bool Make(const backend::HyperConnectionCombine &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t block_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t stream_count = block_count * static_cast<uint64_t>(args.hc_count);
    const uint64_t inject_count = static_cast<uint64_t>(args.token_count) * args.hc_count;
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hc_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.residual, stream_count, bytes) ||
                               !backend::HasElements(args.block_output, block_count, bytes) ||
                               !backend::HasElements(args.inject, inject_count, bytes) ||
                               !backend::HasElements(args.output, stream_count, bytes),
                           false, ERROR, "Invalid OpenCL HyperConnectionCombine operation");
    constexpr uint32_t kLocal = 256U;
    const uint32_t groups = static_cast<uint32_t>((stream_count + kLocal - 1U) / kLocal);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/norm/hyper_connection_kernel/hyper_connection_kernel.cl", "HyperConnectionCombine", groups,
            kLocal, call),
        false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.residual, args.block_output, args.inject, args.token_count,
                              args.hc_count, args.hidden_size, args.output),
        call);
  }
};

} // namespace omni_runtime::kernels::runtime

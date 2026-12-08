#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::MoeTopkRouter> final {
  static bool Make(const backend::MoeTopkRouter &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t logits_count = static_cast<uint64_t>(args.token_count) * args.expert_count;
    const uint64_t out_count = static_cast<uint64_t>(args.token_count) * args.top_k;
    OMNI_RETURN_VAL_IF_LOG(
        args.token_count <= 0 || args.expert_count <= 0 || args.expert_count > 512 ||
            args.top_k <= 0 || args.top_k > args.expert_count ||
            !backend::HasElements(args.logits, logits_count, bytes) ||
            !backend::HasElements(args.expert_ids, out_count, sizeof(int32_t)) ||
            !backend::HasElements(args.expert_weights, out_count, sizeof(float)),
        false, ERROR, "Invalid OpenCL MoeTopkRouter operation");
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/moe/moe_kernel/moe_kernel.cl", "MoeTopkRouter",
                           static_cast<uint32_t>(args.token_count), 64U, call),
                       false);
    const int32_t renorm_flag = args.is_renormalize ? 1 : 0;
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.logits, args.token_count, args.expert_count, args.top_k,
                              renorm_flag, args.expert_ids, args.expert_weights),
        call);
  }
};

template <> struct OpenCLOperator<backend::MoeNvfp4Ffn> final {
  static bool Make(const backend::MoeNvfp4Ffn &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t io_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t meta_count = static_cast<uint64_t>(args.token_count) * args.top_k;
    const uint64_t inter_count = meta_count * static_cast<uint64_t>(args.intermediate_size);
    const uint64_t gate_up_bytes = static_cast<uint64_t>(args.expert_count) *
                                   args.intermediate_size * (args.hidden_size / 64U) * 36U;
    const uint64_t down_bytes = static_cast<uint64_t>(args.expert_count) * args.hidden_size *
                                (args.intermediate_size / 64U) * 36U;
    OMNI_RETURN_VAL_IF_LOG(
        args.token_count <= 0 || args.expert_count <= 0 || args.top_k <= 0 ||
            args.hidden_size <= 0 || args.hidden_size % 64 != 0 || args.intermediate_size <= 0 ||
            args.intermediate_size % 64 != 0 ||
            !backend::HasElements(args.input, io_count, bytes) ||
            !backend::HasElements(args.expert_ids, meta_count, sizeof(int32_t)) ||
            !backend::HasElements(args.expert_weights, meta_count, sizeof(float)) ||
            !backend::HasElements(args.gate_weight, gate_up_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.gate_scales, args.expert_count, sizeof(float)) ||
            !backend::HasElements(args.up_weight, gate_up_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.up_scales, args.expert_count, sizeof(float)) ||
            !backend::HasElements(args.down_weight, down_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.down_scales, args.expert_count, sizeof(float)) ||
            !backend::HasElements(args.intermediate, inter_count, sizeof(float)) ||
            !backend::HasElements(args.output, io_count, bytes),
        false, ERROR, "Invalid OpenCL MoeNvfp4Ffn operation");
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/moe/moe_kernel/moe_kernel.cl", "MoeNvfp4Ffn",
                           static_cast<uint32_t>(args.token_count), 256U, call),
                       false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.input, args.expert_ids, args.expert_weights, args.gate_weight,
                              args.gate_scales, args.up_weight, args.up_scales, args.down_weight,
                              args.down_scales, args.intermediate, args.token_count,
                              args.expert_count, args.top_k, args.hidden_size,
                              args.intermediate_size, args.output),
        call);
  }
};

template <> struct OpenCLOperator<backend::SharedExpertGateAdd> final {
  static bool Make(const backend::SharedExpertGateAdd &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t total = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.routed_output, total, bytes) ||
                               !backend::HasElements(args.shared_output, total, bytes) ||
                               !backend::HasElements(args.gate_logit, args.token_count, bytes) ||
                               !backend::HasElements(args.output, total, bytes),
                           false, ERROR, "Invalid OpenCL SharedExpertGateAdd operation");
    constexpr uint32_t kLocal = 256U;
    const uint32_t groups = static_cast<uint32_t>((total + kLocal - 1U) / kLocal);
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/moe/moe_kernel/moe_kernel.cl", "SharedExpertGateAdd", groups, kLocal, call),
                       false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.routed_output, args.shared_output, args.gate_logit,
                              args.token_count, args.hidden_size, args.output),
        call);
  }
};

} // namespace omni_runtime::kernels::runtime

#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <> struct OpenCLOperator<backend::MoeFp8Ffn> final {
  static bool Make(const backend::MoeFp8Ffn &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t io_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t meta_count = static_cast<uint64_t>(args.token_count) * args.top_k;
    const uint64_t inter_count = meta_count * static_cast<uint64_t>(args.intermediate_size);
    const uint64_t gate_up_bytes = static_cast<uint64_t>(args.expert_count) *
                                   args.intermediate_size * args.hidden_size;
    const uint64_t gate_up_scales = static_cast<uint64_t>(args.expert_count) *
                                    (args.intermediate_size / 128) * (args.hidden_size / 128);
    const uint64_t down_bytes = static_cast<uint64_t>(args.expert_count) * args.hidden_size *
                                args.intermediate_size;
    const uint64_t down_scales = static_cast<uint64_t>(args.expert_count) *
                                 (args.hidden_size / 128) * (args.intermediate_size / 128);
    OMNI_RETURN_VAL_IF_LOG(
        args.token_count <= 0 || args.expert_count <= 0 || args.top_k <= 0 ||
            args.hidden_size <= 0 || args.hidden_size % 128 != 0 || args.intermediate_size <= 0 ||
            args.intermediate_size % 128 != 0 ||
            !backend::HasElements(args.input, io_count, bytes) ||
            !backend::HasElements(args.expert_ids, meta_count, sizeof(int32_t)) ||
            !backend::HasElements(args.expert_weights, meta_count, sizeof(float)) ||
            !backend::HasElements(args.gate_weight, gate_up_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.gate_scales, gate_up_scales, sizeof(float)) ||
            !backend::HasElements(args.up_weight, gate_up_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.up_scales, gate_up_scales, sizeof(float)) ||
            !backend::HasElements(args.down_weight, down_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.down_scales, down_scales, sizeof(float)) ||
            !backend::HasElements(args.intermediate, inter_count, sizeof(float)) ||
            !backend::HasElements(args.output, io_count, bytes),
        false, ERROR, "Invalid OpenCL MoeFp8Ffn operation");
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/moe/moe_fp8_kernel/moe_fp8_kernel.cl", "MoeFp8Ffn",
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

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

#pragma once

#include <algorithm>
#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::PleNgramLookup> final {
  static bool Make(const backend::PleNgramLookup &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const int32_t total_heads = (args.ngram_size - 1) * args.heads_per_ngram;
    const int32_t hist_len = args.ngram_size - 1;
    const uint64_t out_count =
        static_cast<uint64_t>(args.token_count) * total_heads * static_cast<uint64_t>(args.head_dim);
    OMNI_RETURN_VAL_IF_LOG(
        args.token_count <= 0 || args.ngram_size < 2 || args.ngram_size > 8 ||
            args.heads_per_ngram <= 0 || args.head_dim <= 0 || args.vocab_rows == 0U ||
            !backend::HasElements(args.token_ids, args.token_count, sizeof(int32_t)) ||
            !backend::HasElements(args.history, hist_len, sizeof(int32_t)) ||
            !backend::HasElements(args.multipliers, args.ngram_size, sizeof(int64_t)) ||
            !backend::HasElements(args.offsets, total_heads, sizeof(int64_t)) ||
            !backend::HasElements(args.vocab_sizes, total_heads, sizeof(int64_t)) ||
            !backend::HasElements(args.table,
                                  static_cast<uint64_t>(args.vocab_rows) * args.head_dim,
                                  sizeof(uint8_t)) ||
            !backend::HasElements(args.weight_scale, 1U, sizeof(float)) ||
            !backend::HasElements(args.output, out_count, bytes),
        false, ERROR, "Invalid OpenCL PleNgramLookup operation");
    const uint32_t local = static_cast<uint32_t>(std::min(args.head_dim, 256));
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/ssm/ple_kernel/ple_kernel.cl", "PleNgramLookup",
            static_cast<uint32_t>(args.token_count * total_heads), local, call),
        false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.token_ids, args.history, args.multipliers, args.offsets,
                              args.vocab_sizes, args.table, args.weight_scale, args.token_count,
                              args.ngram_size, args.heads_per_ngram, args.head_dim,
                              args.eos_token_id, args.vocab_rows, args.output),
        call);
  }
};

template <> struct OpenCLOperator<backend::PleGateValue> final {
  static bool Make(const backend::PleGateValue &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t v_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t kq_count = v_count * static_cast<uint64_t>(args.hc_count);
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hc_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.key, kq_count, bytes) ||
                               !backend::HasElements(args.query, kq_count, bytes) ||
                               !backend::HasElements(args.value, v_count, bytes) ||
                               !backend::HasElements(args.output, kq_count, bytes),
                           false, ERROR, "Invalid OpenCL PleGateValue operation");
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/ssm/ple_kernel/ple_kernel.cl", "PleGateValue",
            static_cast<uint32_t>(args.token_count * args.hc_count), 256U, call),
        false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.key, args.query, args.value, args.token_count, args.hc_count,
                              args.hidden_size, args.output),
        call);
  }
};

template <> struct OpenCLOperator<backend::DilatedCausalConv1dAdd> final {
  static bool Make(const backend::DilatedCausalConv1dAdd &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const int32_t state_len = (args.kernel_size - 1) * args.dilation;
    const uint64_t elem_count = static_cast<uint64_t>(args.token_count) * args.channels;
    OMNI_RETURN_VAL_IF_LOG(
        args.token_count <= 0 || args.channels <= 0 || args.kernel_size < 2 ||
            args.kernel_size > 8 || args.dilation <= 0 || state_len > 16 ||
            !backend::HasElements(args.input, elem_count, bytes) ||
            !backend::HasElements(args.residual, elem_count, bytes) ||
            !backend::HasElements(args.weight,
                                  static_cast<uint64_t>(args.channels) * args.kernel_size,
                                  sizeof(float)) ||
            !backend::HasElements(args.state, static_cast<uint64_t>(args.channels) * state_len,
                                  sizeof(float)) ||
            !backend::HasElements(args.hidden_state, elem_count, bytes),
        false, ERROR, "Invalid OpenCL DilatedCausalConv1dAdd operation");
    constexpr uint32_t kLocal = 256U;
    const uint32_t groups =
        static_cast<uint32_t>((static_cast<uint64_t>(args.channels) + kLocal - 1U) / kLocal);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/ssm/ple_kernel/ple_kernel.cl", "DilatedCausalConv1dAdd", groups, kLocal, call),
        false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.input, args.residual, args.weight, args.token_count,
                              args.channels, args.kernel_size, args.dilation, args.state,
                              args.hidden_state),
        call);
  }
};

} // namespace omni_runtime::kernels::runtime

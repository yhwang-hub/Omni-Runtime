#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::BatchedPrefixAttention> final {
  static bool Make(const backend::BatchedPrefixAttention &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const bool is_shape_valid =
        args.batch_count > 0 && args.max_prefix_tokens > 0 && args.max_suffix_tokens > 0 &&
        args.query_head_count > 0 && args.key_value_head_count > 0 &&
        args.query_head_count % args.key_value_head_count == 0 && args.head_dim > 0 &&
        args.head_dim <= 128;
    OMNI_RETURN_VAL_IF_LOG(!is_shape_valid, false, ERROR,
                           "Invalid OpenCL BatchedPrefixAttention dimensions");
    const uint64_t q_elems =
        static_cast<uint64_t>(args.batch_count) * args.query_head_count * args.head_dim;
    const uint64_t kv_size = static_cast<uint64_t>(args.key_value_head_count) * args.head_dim;
    const uint64_t kv_batch_elems = static_cast<uint64_t>(args.batch_count) * kv_size;
    const uint64_t prefix_elems = static_cast<uint64_t>(args.max_prefix_tokens) * kv_size;
    const uint64_t suffix_elems =
        static_cast<uint64_t>(args.batch_count) * args.max_suffix_tokens * kv_size;
    OMNI_RETURN_VAL_IF_LOG(
        !backend::HasElements(args.query, q_elems, bytes) ||
            !backend::HasElements(args.key, kv_batch_elems, bytes) ||
            !backend::HasElements(args.value, kv_batch_elems, bytes) ||
            !backend::HasElements(args.prefix_key_cache, prefix_elems, bytes) ||
            !backend::HasElements(args.prefix_value_cache, prefix_elems, bytes) ||
            !backend::HasElements(args.suffix_key_cache, suffix_elems, bytes) ||
            !backend::HasElements(args.suffix_value_cache, suffix_elems, bytes) ||
            !backend::HasElements(args.prefix_length_position, 1U, sizeof(int32_t)) ||
            !backend::HasElements(args.suffix_step, 1U, sizeof(int32_t)) ||
            !backend::HasElements(args.output, q_elems, bytes),
        false, ERROR, "Invalid OpenCL BatchedPrefixAttention tensor views");
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::ConfigureOpenCL(
            "ops/attention/batched_prefix_attention_kernel/batched_prefix_attention_kernel.cl",
            "BatchedPrefixAttention",
            static_cast<uint64_t>(args.batch_count) * args.query_head_count, 128U, call),
        false);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::BindOpenCLArguments(
            std::forward_as_tuple(args.query, args.key, args.value, args.prefix_key_cache,
                                  args.prefix_value_cache, args.suffix_key_cache,
                                  args.suffix_value_cache, args.prefix_length_position,
                                  args.suffix_step, args.batch_count, args.max_prefix_tokens,
                                  args.max_suffix_tokens, args.query_head_count,
                                  args.key_value_head_count, args.head_dim, args.output),
            call),
        false);
    return true;
  }
};

} // namespace omni_runtime::kernels::runtime

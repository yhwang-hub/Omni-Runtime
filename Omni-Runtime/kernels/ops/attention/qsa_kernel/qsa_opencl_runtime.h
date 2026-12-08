#pragma once

#include <cmath>
#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::QsaIndexCompress> final {
  static bool Make(const backend::QsaIndexCompress &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t qk_count =
        static_cast<uint64_t>(args.token_count) * (args.index_n_heads + 1) * args.index_head_dim;
    const uint64_t q_out_count =
        static_cast<uint64_t>(args.token_count) * args.index_n_heads * args.index_head_dim;
    const int32_t max_blocks = args.compress_ratio > 0 ? (args.cache_capacity / args.compress_ratio) : 0;
    OMNI_RETURN_VAL_IF_LOG(
        args.token_count <= 0 || args.index_n_heads <= 0 || args.index_head_dim <= 0 ||
            args.index_head_dim > 256 || args.compress_ratio < 2 || args.rotary_dim <= 0 ||
            args.rotary_dim > args.index_head_dim || !std::isfinite(args.epsilon) ||
            args.epsilon <= 0.0F || max_blocks <= 0 ||
            !backend::HasElements(args.index_qk, qk_count, bytes) ||
            !backend::HasElements(args.position_ids, static_cast<uint64_t>(args.token_count) * 3U,
                                  sizeof(int32_t)) ||
            !backend::HasElements(args.q_norm_weight, args.index_head_dim, sizeof(float)) ||
            !backend::HasElements(args.k_norm_weight, args.index_head_dim, sizeof(float)) ||
            !backend::HasElements(args.pending_keys,
                                  static_cast<uint64_t>(args.compress_ratio) * args.index_head_dim,
                                  sizeof(float)) ||
            !backend::HasElements(args.pending_positions,
                                  static_cast<uint64_t>(args.compress_ratio) * 3U,
                                  sizeof(int32_t)) ||
            !backend::HasElements(args.compressed_k_cache,
                                  static_cast<uint64_t>(max_blocks) * args.index_head_dim,
                                  sizeof(float)) ||
            !backend::HasElements(args.index_q_output, q_out_count, sizeof(float)),
        false, ERROR, "Invalid OpenCL QsaIndexCompress operation");
    const uint32_t groups = static_cast<uint32_t>(args.token_count * args.index_n_heads + 1);
    const int32_t has_cache_pos = args.cache_position.IsValid() ? 1 : 0;
    const backend::DeviceView cache_pos =
        args.cache_position.IsValid() ? args.cache_position : args.position_ids;
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/attention/qsa_kernel/qsa_kernel.cl", "QsaIndexCompress", groups, 128U, call),
                       false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.index_qk, args.position_ids, args.q_norm_weight,
                              args.k_norm_weight, args.pending_keys, args.pending_positions,
                              args.compressed_k_cache, cache_pos, has_cache_pos, args.token_count,
                              args.start_position, args.index_n_heads, args.index_head_dim,
                              args.compress_ratio, args.rotary_dim, args.temporal_section,
                              args.height_section, args.width_section, args.frequency_base,
                              args.epsilon, args.cache_capacity, args.index_q_output),
        call);
  }
};

template <> struct OpenCLOperator<backend::QsaSparseAttention> final {
  static bool Make(const backend::QsaSparseAttention &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t q_count =
        static_cast<uint64_t>(args.query_token_count) * args.query_head_count * args.head_dim;
    const uint64_t kv_count =
        static_cast<uint64_t>(args.cached_token_count) * args.key_value_head_count * args.head_dim;
    OMNI_RETURN_VAL_IF_LOG(
        args.query_token_count <= 0 || args.query_head_count <= 0 ||
            args.key_value_head_count <= 0 || args.query_head_count % args.key_value_head_count != 0 ||
            args.cached_token_count <= 0 || args.head_dim <= 0 || args.head_dim > 256 ||
            args.indexer_budget <= 0 || !backend::HasElements(args.query, q_count, bytes) ||
            !backend::HasElements(args.key_cache, kv_count, bytes) ||
            !backend::HasElements(args.value_cache, kv_count, bytes) ||
            !backend::HasElements(args.output, q_count, bytes),
        false, ERROR, "Invalid OpenCL QsaSparseAttention operation");
    const int32_t has_cache_pos = args.cache_position.IsValid() ? 1 : 0;
    const backend::DeviceView cache_pos =
        args.cache_position.IsValid() ? args.cache_position : args.query;
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/attention/qsa_kernel/qsa_kernel.cl", "QsaSparseAttention",
                           static_cast<uint32_t>(args.query_token_count * args.query_head_count),
                           256U, call),
                       false);
    return backend::opencl_internal::BindOpenCLArguments(
        std::forward_as_tuple(args.query, args.key_cache, args.value_cache, cache_pos,
                              has_cache_pos, args.query_token_count, args.query_head_count,
                              args.key_value_head_count, args.cached_token_count,
                              args.start_position, args.head_dim, args.indexer_budget, args.output),
        call);
  }
};

} // namespace omni_runtime::kernels::runtime

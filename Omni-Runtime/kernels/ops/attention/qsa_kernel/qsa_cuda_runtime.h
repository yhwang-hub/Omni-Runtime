#pragma once

#include <cmath>
#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> struct CudaOperator<T, backend::QsaIndexCompress> final {
  static bool Launch(const backend::QsaIndexCompress &args) {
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
            !backend::HasElements(args.index_qk, qk_count, sizeof(T)) ||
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
        false, ERROR, "Invalid CUDA QsaIndexCompress operation");
    const uint32_t blocks = static_cast<uint32_t>(args.token_count * args.index_n_heads + 1);
    const int32_t *const cache_pos_ptr =
        args.cache_position.IsValid()
            ? backend::cuda_internal::CudaAddress<int32_t>(args.cache_position)
            : nullptr;
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_QsaIndexCompress",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/attention/qsa_kernel/qsa_kernel.cuh",
            "omni_runtime::kernels::qsa_kernel::QsaIndexCompressImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {blocks, 1U, 1U}, .block_dim = {128U, 1U, 1U}, .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.index_qk),
        backend::cuda_internal::CudaAddress<int32_t>(args.position_ids),
        backend::cuda_internal::CudaAddress<float>(args.q_norm_weight),
        backend::cuda_internal::CudaAddress<float>(args.k_norm_weight),
        backend::cuda_internal::CudaAddress<float>(args.pending_keys),
        backend::cuda_internal::CudaAddress<int32_t>(args.pending_positions),
        backend::cuda_internal::CudaAddress<float>(args.compressed_k_cache), cache_pos_ptr,
        args.token_count, args.start_position, args.index_n_heads, args.index_head_dim,
        args.compress_ratio, args.rotary_dim, args.temporal_section, args.height_section,
        args.width_section, args.frequency_base, args.epsilon, args.cache_capacity,
        backend::cuda_internal::CudaAddress<float>(args.index_q_output));
  }
};

template <typename T> struct CudaOperator<T, backend::QsaSparseAttention> final {
  static bool Launch(const backend::QsaSparseAttention &args) {
    const uint64_t q_count =
        static_cast<uint64_t>(args.query_token_count) * args.query_head_count * args.head_dim;
    const uint64_t kv_count =
        static_cast<uint64_t>(args.cached_token_count) * args.key_value_head_count * args.head_dim;
    OMNI_RETURN_VAL_IF_LOG(
        args.query_token_count <= 0 || args.query_head_count <= 0 ||
            args.key_value_head_count <= 0 || args.query_head_count % args.key_value_head_count != 0 ||
            args.cached_token_count <= 0 || args.head_dim <= 0 || args.head_dim > 256 ||
            args.indexer_budget <= 0 || !backend::HasElements(args.query, q_count, sizeof(T)) ||
            !backend::HasElements(args.key_cache, kv_count, sizeof(T)) ||
            !backend::HasElements(args.value_cache, kv_count, sizeof(T)) ||
            !backend::HasElements(args.output, q_count, sizeof(T)),
        false, ERROR, "Invalid CUDA QsaSparseAttention operation");
    const int32_t *const cache_pos_ptr =
        args.cache_position.IsValid()
            ? backend::cuda_internal::CudaAddress<int32_t>(args.cache_position)
            : nullptr;
    const float *const index_q_ptr =
        args.index_q.IsValid() ? backend::cuda_internal::CudaAddress<float>(args.index_q) : nullptr;
    const float *const comp_k_ptr =
        args.compressed_k_cache.IsValid()
            ? backend::cuda_internal::CudaAddress<float>(args.compressed_k_cache)
            : nullptr;
    const int32_t group_size = args.query_head_count / args.key_value_head_count;
    if (args.query_token_count >= 1 && args.query_token_count <= 8 && args.head_dim == 256 &&
        group_size <= 8 && args.decode_partials.IsValid()) {
      const int32_t max_partitions = std::max(1, (args.cached_token_count + 127) / 128);
      const int32_t target_parts = args.query_token_count == 1 ? 24 : 8;
      const int32_t partitions = std::min(target_parts, max_partitions);
      const uint64_t needed_partials = static_cast<uint64_t>(args.query_token_count) *
                                       args.query_head_count * partitions * 258ULL;
      if (backend::HasElements(args.decode_partials, needed_partials, sizeof(float))) {
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_QsaDecodeSplit",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/attention/qsa_kernel/qsa_kernel.cuh",
                    "omni_runtime::kernels::qsa_kernel::QsaDecodeSplitImpl"),
                backend::KernelLaunchConfig{
                    .grid_dim = {static_cast<uint32_t>(args.key_value_head_count),
                                 static_cast<uint32_t>(partitions),
                                 static_cast<uint32_t>(args.query_token_count)},
                    .block_dim = {32U, static_cast<uint32_t>(group_size), 1U},
                    .shared_memory_bytes = 0U},
                backend::cuda_internal::CudaAddress<T>(args.query), index_q_ptr,
                backend::cuda_internal::CudaAddress<T>(args.key_cache),
                backend::cuda_internal::CudaAddress<T>(args.value_cache), comp_k_ptr, cache_pos_ptr,
                args.query_token_count, args.query_head_count, args.key_value_head_count,
                args.cached_token_count, args.start_position, args.index_n_heads,
                args.index_head_dim, args.indexer_budget, args.compress_ratio, partitions,
                backend::cuda_internal::CudaAddress<float>(args.decode_partials)),
            false);
        return CudaKernelRuntime::CompileAndLaunch(
            "backend_QsaDecodeMerge",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/attention/qsa_kernel/qsa_kernel.cuh",
                "omni_runtime::kernels::qsa_kernel::QsaDecodeMergeImpl"),
            backend::KernelLaunchConfig{
                .grid_dim = {static_cast<uint32_t>(args.query_head_count),
                             static_cast<uint32_t>(args.query_token_count), 1U},
                .block_dim = {256U, 1U, 1U},
                .shared_memory_bytes = 0U},
            backend::cuda_internal::CudaAddress<float>(args.decode_partials),
            args.query_token_count, args.query_head_count, partitions,
            backend::cuda_internal::CudaAddress<T>(args.output));
      }
    }
    if (args.query_token_count > 8 && args.head_dim == 256 && group_size >= 1 && group_size <= 8) {
      return CudaKernelRuntime::CompileAndLaunch(
          "backend_QsaPrefillGqa",
          CudaKernelRuntime::MakeKernelSource<T>(
              "kernels/ops/attention/qsa_kernel/qsa_kernel.cuh",
              "omni_runtime::kernels::qsa_kernel::QsaPrefillGqaImpl"),
          backend::KernelLaunchConfig{
              .grid_dim = {static_cast<uint32_t>(args.query_token_count),
                           static_cast<uint32_t>(args.key_value_head_count), 1U},
              .block_dim = {32U, static_cast<uint32_t>(group_size), 1U},
              .shared_memory_bytes = 0U},
          backend::cuda_internal::CudaAddress<T>(args.query), index_q_ptr,
          backend::cuda_internal::CudaAddress<T>(args.key_cache),
          backend::cuda_internal::CudaAddress<T>(args.value_cache), comp_k_ptr, cache_pos_ptr,
          args.query_token_count, args.query_head_count, args.key_value_head_count,
          args.cached_token_count, args.start_position, args.index_n_heads, args.index_head_dim,
          args.indexer_budget, args.compress_ratio,
          backend::cuda_internal::CudaAddress<T>(args.output));
    }
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_QsaSparseAttention",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/attention/qsa_kernel/qsa_kernel.cuh",
            "omni_runtime::kernels::qsa_kernel::QsaSparseAttentionImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>(args.query_token_count),
                         static_cast<uint32_t>(args.query_head_count), 1U},
            .block_dim = {256U, 1U, 1U},
            .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.query), index_q_ptr,
        backend::cuda_internal::CudaAddress<T>(args.key_cache),
        backend::cuda_internal::CudaAddress<T>(args.value_cache), comp_k_ptr, cache_pos_ptr,
        args.query_token_count, args.query_head_count, args.key_value_head_count,
        args.cached_token_count, args.start_position, args.head_dim, args.index_n_heads,
        args.index_head_dim, args.indexer_budget, args.compress_ratio,
        backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> struct CudaOperator<T, backend::BatchedPrefixAttention> final {
  static bool Launch(const backend::BatchedPrefixAttention &args) {
    const bool is_shape_valid =
        args.batch_count > 0 && args.max_prefix_tokens > 0 && args.max_suffix_tokens > 0 &&
        args.query_head_count > 0 && args.key_value_head_count > 0 &&
        args.query_head_count % args.key_value_head_count == 0 && args.head_dim > 0 &&
        args.head_dim <= 128;
    OMNI_RETURN_VAL_IF_LOG(!is_shape_valid, false, ERROR,
                           "Invalid CUDA BatchedPrefixAttention dimensions");
    const uint64_t q_elems =
        static_cast<uint64_t>(args.batch_count) * args.query_head_count * args.head_dim;
    const uint64_t kv_size = static_cast<uint64_t>(args.key_value_head_count) * args.head_dim;
    const uint64_t kv_batch_elems = static_cast<uint64_t>(args.batch_count) * kv_size;
    const uint64_t prefix_elems = static_cast<uint64_t>(args.max_prefix_tokens) * kv_size;
    const uint64_t suffix_elems =
        static_cast<uint64_t>(args.batch_count) * args.max_suffix_tokens * kv_size;
    OMNI_RETURN_VAL_IF_LOG(
        !backend::HasElements(args.query, q_elems, sizeof(T)) ||
            !backend::HasElements(args.key, kv_batch_elems, sizeof(T)) ||
            !backend::HasElements(args.value, kv_batch_elems, sizeof(T)) ||
            !backend::HasElements(args.prefix_key_cache, prefix_elems, sizeof(T)) ||
            !backend::HasElements(args.prefix_value_cache, prefix_elems, sizeof(T)) ||
            !backend::HasElements(args.suffix_key_cache, suffix_elems, sizeof(T)) ||
            !backend::HasElements(args.suffix_value_cache, suffix_elems, sizeof(T)) ||
            !backend::HasElements(args.prefix_length_position, 1U, sizeof(int32_t)) ||
            !backend::HasElements(args.suffix_step, 1U, sizeof(int32_t)) ||
            !backend::HasElements(args.output, q_elems, sizeof(T)),
        false, ERROR, "Invalid CUDA BatchedPrefixAttention tensor views");

    const std::string include =
        "kernels/ops/attention/batched_prefix_attention_kernel/"
        "batched_prefix_attention_kernel.cuh";
    const uint32_t store_blocks =
        static_cast<uint32_t>(std::min<uint64_t>((kv_batch_elems + 255U) / 256U, 65535U));
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "backend_BatchedPrefixAttention_store",
            CudaKernelRuntime::MakeKernelSource<T>(
                include,
                "omni_runtime::kernels::batched_prefix_attention_kernel::StoreSuffixKvImpl"),
            {.grid_dim = {store_blocks, 1U, 1U},
             .block_dim = {256U, 1U, 1U},
             .shared_memory_bytes = 0},
            backend::cuda_internal::CudaAddress<const T>(args.key),
            backend::cuda_internal::CudaAddress<const T>(args.value), args.batch_count,
            static_cast<int32_t>(kv_size), args.max_suffix_tokens,
            backend::cuda_internal::CudaAddress<const int32_t>(args.suffix_step),
            backend::cuda_internal::CudaAddress<T>(args.suffix_key_cache),
            backend::cuda_internal::CudaAddress<T>(args.suffix_value_cache)),
        false);

    return CudaKernelRuntime::CompileAndLaunch(
        "backend_BatchedPrefixAttention",
        CudaKernelRuntime::MakeKernelSource<T>(
            include,
            "omni_runtime::kernels::batched_prefix_attention_kernel::BatchedPrefixAttentionImpl"),
        {.grid_dim = {static_cast<uint32_t>(args.batch_count),
                      static_cast<uint32_t>(args.query_head_count), 1U},
         .block_dim = {128U, 1U, 1U},
         .shared_memory_bytes = 0},
        backend::cuda_internal::CudaAddress<const T>(args.query),
        backend::cuda_internal::CudaAddress<const T>(args.prefix_key_cache),
        backend::cuda_internal::CudaAddress<const T>(args.prefix_value_cache),
        backend::cuda_internal::CudaAddress<const T>(args.suffix_key_cache),
        backend::cuda_internal::CudaAddress<const T>(args.suffix_value_cache),
        backend::cuda_internal::CudaAddress<const int32_t>(args.prefix_length_position),
        backend::cuda_internal::CudaAddress<const int32_t>(args.suffix_step), args.batch_count,
        args.max_prefix_tokens, args.max_suffix_tokens, args.query_head_count,
        args.key_value_head_count, args.head_dim,
        backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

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

template <typename T> struct CudaOperator<T, backend::PleNgramLookup> final {
  static bool Launch(const backend::PleNgramLookup &args) {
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
            !backend::HasElements(args.output, out_count, sizeof(T)),
        false, ERROR, "Invalid CUDA PleNgramLookup operation");
    const uint32_t threads = static_cast<uint32_t>(std::min(args.head_dim, 256));
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "backend_PleNgramLookup",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/ssm/ple_kernel/ple_kernel.cuh",
                "omni_runtime::kernels::ple_kernel::PleNgramLookupImpl"),
            backend::KernelLaunchConfig{
                .grid_dim = {static_cast<uint32_t>(args.token_count * total_heads), 1U, 1U},
                .block_dim = {threads, 1U, 1U},
                .shared_memory_bytes = 0U},
            backend::cuda_internal::CudaAddress<int32_t>(args.token_ids),
            backend::cuda_internal::CudaAddress<int32_t>(args.history),
            backend::cuda_internal::CudaAddress<int64_t>(args.multipliers),
            backend::cuda_internal::CudaAddress<int64_t>(args.offsets),
            backend::cuda_internal::CudaAddress<int64_t>(args.vocab_sizes),
            backend::cuda_internal::CudaAddress<uint8_t>(args.table),
            backend::cuda_internal::CudaAddress<float>(args.weight_scale), args.token_count,
            args.ngram_size, args.heads_per_ngram, args.head_dim, args.eos_token_id,
            args.vocab_rows, backend::cuda_internal::CudaAddress<T>(args.output)),
        false);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_PleNgramUpdateHistory",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/ssm/ple_kernel/ple_kernel.cuh",
            "omni_runtime::kernels::ple_kernel::PleNgramUpdateHistoryImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {1U, 1U, 1U}, .block_dim = {1U, 1U, 1U}, .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<int32_t>(args.token_ids), args.token_count, hist_len,
        backend::cuda_internal::CudaAddress<int32_t>(args.history));
  }
};

template <typename T> struct CudaOperator<T, backend::PleGateValue> final {
  static bool Launch(const backend::PleGateValue &args) {
    const uint64_t v_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t kq_count = v_count * static_cast<uint64_t>(args.hc_count);
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hc_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.key, kq_count, sizeof(T)) ||
                               !backend::HasElements(args.query, kq_count, sizeof(T)) ||
                               !backend::HasElements(args.value, v_count, sizeof(T)) ||
                               !backend::HasElements(args.output, kq_count, sizeof(T)),
                           false, ERROR, "Invalid CUDA PleGateValue operation");
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_PleGateValue",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/ssm/ple_kernel/ple_kernel.cuh",
            "omni_runtime::kernels::ple_kernel::PleGateValueImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>(args.token_count * args.hc_count), 1U, 1U},
            .block_dim = {256U, 1U, 1U},
            .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.key),
        backend::cuda_internal::CudaAddress<T>(args.query),
        backend::cuda_internal::CudaAddress<T>(args.value), args.token_count, args.hc_count,
        args.hidden_size, backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::DilatedCausalConv1dAdd> final {
  static bool Launch(const backend::DilatedCausalConv1dAdd &args) {
    const int32_t state_len = (args.kernel_size - 1) * args.dilation;
    const uint64_t elem_count = static_cast<uint64_t>(args.token_count) * args.channels;
    OMNI_RETURN_VAL_IF_LOG(
        args.token_count <= 0 || args.channels <= 0 || args.kernel_size < 2 ||
            args.kernel_size > 8 || args.dilation <= 0 || state_len > 16 ||
            !backend::HasElements(args.input, elem_count, sizeof(T)) ||
            !backend::HasElements(args.residual, elem_count, sizeof(T)) ||
            !backend::HasElements(args.weight,
                                  static_cast<uint64_t>(args.channels) * args.kernel_size,
                                  sizeof(float)) ||
            !backend::HasElements(args.state, static_cast<uint64_t>(args.channels) * state_len,
                                  sizeof(float)) ||
            !backend::HasElements(args.hidden_state, elem_count, sizeof(T)),
        false, ERROR, "Invalid CUDA DilatedCausalConv1dAdd operation");
    constexpr uint32_t kThreads = 256U;
    const uint32_t blocks =
        static_cast<uint32_t>((static_cast<uint64_t>(args.channels) + kThreads - 1U) / kThreads);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_DilatedCausalConv1dAdd",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/ssm/ple_kernel/ple_kernel.cuh",
            "omni_runtime::kernels::ple_kernel::DilatedCausalConv1dAddImpl"),
        backend::KernelLaunchConfig{.grid_dim = {blocks, 1U, 1U},
                                    .block_dim = {kThreads, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.input),
        backend::cuda_internal::CudaAddress<T>(args.residual),
        backend::cuda_internal::CudaAddress<float>(args.weight), args.token_count, args.channels,
        args.kernel_size, args.dilation, backend::cuda_internal::CudaAddress<float>(args.state),
        backend::cuda_internal::CudaAddress<T>(args.hidden_state));
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

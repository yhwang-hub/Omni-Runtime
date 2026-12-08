#pragma once

#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> struct CudaOperator<T, backend::DFlashGroupedConv> final {
  static bool Launch(const backend::DFlashGroupedConv &args) {
    const uint64_t io_count = static_cast<uint64_t>(args.block_size) * args.hidden_size;
    const int32_t num_groups = args.group_size > 0 ? args.hidden_size / args.group_size : 0;
    const uint64_t coeff_count =
        static_cast<uint64_t>(args.block_size) * 2U * args.taps * num_groups;
    const uint64_t base_count = 2ULL * args.taps * args.hidden_size;
    OMNI_RETURN_VAL_IF_LOG(
        args.block_size <= 0 || args.hidden_size <= 0 || args.group_size <= 0 ||
            args.hidden_size % args.group_size != 0 || args.taps <= 0 ||
            (args.side != 0 && args.side != 1) ||
            !backend::HasElements(args.input, io_count, sizeof(T)) ||
            !backend::HasElements(args.coeff, coeff_count, sizeof(T)) ||
            !backend::HasElements(args.base_kernel, base_count, sizeof(float)) ||
            !backend::HasElements(args.output, io_count, sizeof(T)),
        false, ERROR, "Invalid CUDA DFlashGroupedConv operation");
    constexpr uint32_t kThreads = 256U;
    const uint32_t blocks = static_cast<uint32_t>((io_count + kThreads - 1U) / kThreads);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_DFlashGroupedConv",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dflash2_kernel/dflash2_kernel.cuh",
            "omni_runtime::kernels::dflash2_kernel::DFlashGroupedConvImpl"),
        backend::KernelLaunchConfig{.grid_dim = {blocks, 1U, 1U},
                                    .block_dim = {kThreads, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.input),
        backend::cuda_internal::CudaAddress<T>(args.coeff),
        backend::cuda_internal::CudaAddress<float>(args.base_kernel), args.block_size,
        args.hidden_size, args.group_size, args.taps, args.side,
        backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::DFlash2CandidateSelect> final {
  static bool Launch(const backend::DFlash2CandidateSelect &args) {
    const int32_t draft_rows = args.block_size - 1;
    const int32_t num_chunks = (args.vocab_size + 255) / 256;
    OMNI_RETURN_VAL_IF_LOG(
        draft_rows <= 0 || args.vocab_size <= 0 || args.rank <= 0 || args.rank > 256 ||
            !backend::HasElements(args.logits, static_cast<uint64_t>(draft_rows) * args.vocab_size,
                                  sizeof(T)) ||
            !backend::HasElements(args.hidden_proj, static_cast<uint64_t>(draft_rows) * args.rank,
                                  sizeof(T)) ||
            !backend::HasElements(args.pred_codebook,
                                  static_cast<uint64_t>(args.vocab_size) * args.rank,
                                  sizeof(uint16_t)) ||
            !backend::HasElements(args.succ_codebook,
                                  static_cast<uint64_t>(args.vocab_size) * args.rank,
                                  sizeof(uint16_t)) ||
            !backend::HasElements(args.anchor_token, 1U, sizeof(int32_t)) ||
            !backend::HasElements(args.chunk_max_scratch,
                                  static_cast<uint64_t>(draft_rows) * num_chunks, sizeof(float)) ||
            !backend::HasElements(args.cand_ids_scratch, static_cast<uint64_t>(draft_rows) * 16U,
                                  sizeof(int32_t)) ||
            !backend::HasElements(args.cand_vals_scratch, static_cast<uint64_t>(draft_rows) * 16U,
                                  sizeof(float)) ||
            !backend::HasElements(args.output, draft_rows, sizeof(int32_t)),
        false, ERROR, "Invalid CUDA DFlash2CandidateSelect operation");
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "backend_DFlash2ChunkMax",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/speculative/dflash2_kernel/dflash2_kernel.cuh",
                "omni_runtime::kernels::dflash2_kernel::DFlash2ChunkMaxImpl"),
            backend::KernelLaunchConfig{
                .grid_dim = {static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(draft_rows),
                             1U},
                .block_dim = {256U, 1U, 1U},
                .shared_memory_bytes = 0U},
            backend::cuda_internal::CudaAddress<T>(args.logits), args.vocab_size, num_chunks,
            backend::cuda_internal::CudaAddress<float>(args.chunk_max_scratch)),
        false);
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "backend_DFlash2SelectTop16",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/speculative/dflash2_kernel/dflash2_kernel.cuh",
                "omni_runtime::kernels::dflash2_kernel::DFlash2SelectTop16Impl"),
            backend::KernelLaunchConfig{.grid_dim = {static_cast<uint32_t>(draft_rows), 1U, 1U},
                                        .block_dim = {256U, 1U, 1U},
                                        .shared_memory_bytes = 0U},
            backend::cuda_internal::CudaAddress<T>(args.logits),
            backend::cuda_internal::CudaAddress<float>(args.chunk_max_scratch), args.vocab_size,
            num_chunks, backend::cuda_internal::CudaAddress<int32_t>(args.cand_ids_scratch),
            backend::cuda_internal::CudaAddress<float>(args.cand_vals_scratch)),
        false);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_DFlash2GreedyWalk",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dflash2_kernel/dflash2_kernel.cuh",
            "omni_runtime::kernels::dflash2_kernel::DFlash2GreedyWalkImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {1U, 1U, 1U}, .block_dim = {256U, 1U, 1U}, .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<int32_t>(args.cand_ids_scratch),
        backend::cuda_internal::CudaAddress<float>(args.cand_vals_scratch),
        backend::cuda_internal::CudaAddress<T>(args.hidden_proj),
        backend::cuda_internal::CudaAddress<__nv_bfloat16>(args.pred_codebook),
        backend::cuda_internal::CudaAddress<__nv_bfloat16>(args.succ_codebook),
        backend::cuda_internal::CudaAddress<int32_t>(args.anchor_token), draft_rows, args.rank,
        backend::cuda_internal::CudaAddress<int32_t>(args.output));
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

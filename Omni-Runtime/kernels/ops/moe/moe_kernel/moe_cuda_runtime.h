#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/api/kernel_workspace.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> struct CudaOperator<T, backend::MoeTopkRouter> final {
  static bool Launch(const backend::MoeTopkRouter &args) {
    const uint64_t logits_count = static_cast<uint64_t>(args.token_count) * args.expert_count;
    const uint64_t out_count = static_cast<uint64_t>(args.token_count) * args.top_k;
    OMNI_RETURN_VAL_IF_LOG(
        args.token_count <= 0 || args.expert_count <= 0 || args.expert_count > 512 ||
            args.top_k <= 0 || args.top_k > args.expert_count ||
            !backend::HasElements(args.logits, logits_count, sizeof(T)) ||
            !backend::HasElements(args.expert_ids, out_count, sizeof(int32_t)) ||
            !backend::HasElements(args.expert_weights, out_count, sizeof(float)),
        false, ERROR, "Invalid CUDA MoeTopkRouter operation");
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_MoeTopkRouter",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
            "omni_runtime::kernels::moe_kernel::MoeTopkRouterImpl"),
        backend::KernelLaunchConfig{.grid_dim = {static_cast<uint32_t>(args.token_count), 1U, 1U},
                                    .block_dim = {256U, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.logits), args.token_count, args.expert_count,
        args.top_k, args.is_renormalize,
        backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids),
        backend::cuda_internal::CudaAddress<float>(args.expert_weights));
  }
};

template <typename T> struct CudaOperator<T, backend::MoeNvfp4Ffn> final {
  static bool Launch(const backend::MoeNvfp4Ffn &args) {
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
            !backend::HasElements(args.input, io_count, sizeof(T)) ||
            !backend::HasElements(args.expert_ids, meta_count, sizeof(int32_t)) ||
            !backend::HasElements(args.expert_weights, meta_count, sizeof(float)) ||
            !backend::HasElements(args.gate_weight, gate_up_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.gate_scales, args.expert_count, sizeof(float)) ||
            !backend::HasElements(args.up_weight, gate_up_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.up_scales, args.expert_count, sizeof(float)) ||
            !backend::HasElements(args.down_weight, down_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.down_scales, args.expert_count, sizeof(float)) ||
            !backend::HasElements(args.intermediate, inter_count, sizeof(float)) ||
            !backend::HasElements(args.output, io_count, sizeof(T)),
        false, ERROR, "Invalid CUDA MoeNvfp4Ffn operation");
    constexpr uint32_t kWarpsPerBlock = 8U;
    const uint32_t phase1_y =
        static_cast<uint32_t>((args.intermediate_size + kWarpsPerBlock - 1U) / kWarpsPerBlock);
    const uint32_t phase2_y =
        static_cast<uint32_t>((args.hidden_size + kWarpsPerBlock - 1U) / kWarpsPerBlock);
    const bool use_grouped_verify =
        args.token_count >= 2 && args.token_count <= 8 && args.token_count * args.top_k <= 64;
    if (use_grouped_verify) {
      backend::DeviceView verify_meta;
      if (api::KernelWorkspaceArena::DefaultCudaArena().AcquireWorkspace(
              "moe_verify_meta", 512U, &verify_meta)) {
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoeBuildGroupMeta",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                    "omni_runtime::kernels::moe_kernel::MoeBuildGroupMetaImpl"),
                backend::KernelLaunchConfig{.grid_dim = {1U, 1U, 1U},
                                            .block_dim = {64U, 1U, 1U},
                                            .shared_memory_bytes = 0U},
                backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids),
                args.token_count * args.top_k, verify_meta.data),
            false);
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoeNvfp4GroupedGateUpSwiGLU",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                    "omni_runtime::kernels::moe_kernel::MoeNvfp4GroupedGateUpSwiGLUImpl"),
                backend::KernelLaunchConfig{
                    .grid_dim = {static_cast<uint32_t>(args.token_count * args.top_k), phase1_y,
                                 1U},
                    .block_dim = {32U, kWarpsPerBlock, 1U},
                    .shared_memory_bytes = 0U},
                backend::cuda_internal::CudaAddress<T>(args.input),
                static_cast<const void *>(verify_meta.data),
                backend::cuda_internal::CudaAddress<uint8_t>(args.gate_weight),
                backend::cuda_internal::CudaAddress<float>(args.gate_scales),
                backend::cuda_internal::CudaAddress<uint8_t>(args.up_weight),
                backend::cuda_internal::CudaAddress<float>(args.up_scales), args.top_k,
                args.hidden_size, args.intermediate_size,
                backend::cuda_internal::CudaAddress<float>(args.intermediate)),
            false);
        return CudaKernelRuntime::CompileAndLaunch(
            "backend_MoeNvfp4DownAccum",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                "omni_runtime::kernels::moe_kernel::MoeNvfp4DownAccumImpl"),
            backend::KernelLaunchConfig{
                .grid_dim = {static_cast<uint32_t>(args.token_count), phase2_y, 1U},
                .block_dim = {32U, kWarpsPerBlock, 1U},
                .shared_memory_bytes = 0U},
            backend::cuda_internal::CudaAddress<float>(args.intermediate),
            backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids),
            backend::cuda_internal::CudaAddress<float>(args.expert_weights),
            backend::cuda_internal::CudaAddress<uint8_t>(args.down_weight),
            backend::cuda_internal::CudaAddress<float>(args.down_scales), args.token_count,
            args.top_k, args.hidden_size, args.intermediate_size,
            backend::cuda_internal::CudaAddress<T>(args.output));
      }
    }
    const bool use_prefill_grouped = args.token_count > 8 && args.expert_count <= 512 &&
                                     args.token_count * args.top_k <= 8192;
    if (use_prefill_grouped) {
      const uint64_t alloc_io_count =
          static_cast<uint64_t>(std::max(512, args.token_count)) *
          static_cast<uint64_t>(args.hidden_size);
      const size_t required_accum_bytes = alloc_io_count * sizeof(float);
      backend::DeviceView prefill_meta;
      backend::DeviceView prefill_accum;
      auto &arena = api::KernelWorkspaceArena::DefaultCudaArena();
      // sizeof(MoePrefillMeta) = (512 + 513 + 8192 + 8192) * 4 = 69636 bytes -> 70 KiB.
      if (arena.AcquireWorkspace("moe_prefill_meta", 71680U, &prefill_meta) &&
          arena.AcquireWorkspace("moe_prefill_accum", required_accum_bytes, &prefill_accum)) {
        const int32_t total_pairs = args.token_count * args.top_k;
        const uint32_t pair_blocks = static_cast<uint32_t>((total_pairs + 255) / 256);
        const uint32_t out_blocks = static_cast<uint32_t>(
            (std::max<uint64_t>(io_count, static_cast<uint64_t>(args.expert_count)) + 255ULL) /
            256ULL);
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoePrefillPrepare",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                    "omni_runtime::kernels::moe_kernel::MoePrefillPrepareImpl"),
                backend::KernelLaunchConfig{.grid_dim = {out_blocks, 1U, 1U},
                                            .block_dim = {256U, 1U, 1U},
                                            .shared_memory_bytes = 0U},
                prefill_meta.data, args.expert_count, prefill_accum.data, io_count),
            false);
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoePrefillCountAndRank",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                    "omni_runtime::kernels::moe_kernel::MoePrefillCountAndRankImpl"),
                backend::KernelLaunchConfig{.grid_dim = {pair_blocks, 1U, 1U},
                                            .block_dim = {256U, 1U, 1U},
                                            .shared_memory_bytes = 0U},
                backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids), total_pairs,
                prefill_meta.data),
            false);
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoePrefillPrefixSum",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                    "omni_runtime::kernels::moe_kernel::MoePrefillPrefixSumImpl"),
                backend::KernelLaunchConfig{.grid_dim = {1U, 1U, 1U},
                                            .block_dim = {32U, 1U, 1U},
                                            .shared_memory_bytes = 0U},
                prefill_meta.data, args.expert_count),
            false);
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoePrefillScatter",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                    "omni_runtime::kernels::moe_kernel::MoePrefillScatterImpl"),
                backend::KernelLaunchConfig{.grid_dim = {pair_blocks, 1U, 1U},
                                            .block_dim = {256U, 1U, 1U},
                                            .shared_memory_bytes = 0U},
                backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids), total_pairs,
                prefill_meta.data),
            false);
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoeNvfp4PrefillGateUpSwiGLU",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                    "omni_runtime::kernels::moe_kernel::MoeNvfp4PrefillGateUpSwiGLUImpl"),
                backend::KernelLaunchConfig{
                    .grid_dim = {phase1_y, static_cast<uint32_t>(args.expert_count), 1U},
                    .block_dim = {32U, kWarpsPerBlock, 1U},
                    .shared_memory_bytes = 0U},
                backend::cuda_internal::CudaAddress<T>(args.input),
                static_cast<const void *>(prefill_meta.data),
                backend::cuda_internal::CudaAddress<uint8_t>(args.gate_weight),
                backend::cuda_internal::CudaAddress<float>(args.gate_scales),
                backend::cuda_internal::CudaAddress<uint8_t>(args.up_weight),
                backend::cuda_internal::CudaAddress<float>(args.up_scales), args.top_k,
                args.hidden_size, args.intermediate_size,
                backend::cuda_internal::CudaAddress<float>(args.intermediate)),
            false);
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoeNvfp4PrefillDown",
                CudaKernelRuntime::MakeKernelSource<T>(
                    "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                    "omni_runtime::kernels::moe_kernel::MoeNvfp4PrefillDownImpl"),
                backend::KernelLaunchConfig{
                    .grid_dim = {phase2_y, static_cast<uint32_t>(args.expert_count), 1U},
                    .block_dim = {32U, kWarpsPerBlock, 1U},
                    .shared_memory_bytes = 0U},
                backend::cuda_internal::CudaAddress<float>(args.intermediate),
                static_cast<const void *>(prefill_meta.data),
                backend::cuda_internal::CudaAddress<float>(args.expert_weights),
                backend::cuda_internal::CudaAddress<uint8_t>(args.down_weight),
                backend::cuda_internal::CudaAddress<float>(args.down_scales), args.top_k,
                args.hidden_size, args.intermediate_size, prefill_accum.data),
            false);
        return CudaKernelRuntime::CompileAndLaunch(
            "backend_MoePrefillFinalizeOutput",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                "omni_runtime::kernels::moe_kernel::MoePrefillFinalizeOutputImpl"),
            backend::KernelLaunchConfig{.grid_dim = {static_cast<uint32_t>((io_count + 255ULL) /
                                                                           256ULL),
                                                     1U, 1U},
                                        .block_dim = {256U, 1U, 1U},
                                        .shared_memory_bytes = 0U},
            static_cast<const void *>(prefill_accum.data), io_count,
            backend::cuda_internal::CudaAddress<T>(args.output));
      }
    }
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "backend_MoeNvfp4GateUpSwiGLU",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
                "omni_runtime::kernels::moe_kernel::MoeNvfp4GateUpSwiGLUImpl"),
            backend::KernelLaunchConfig{
                .grid_dim = {static_cast<uint32_t>(args.token_count * args.top_k), phase1_y, 1U},
                .block_dim = {32U, kWarpsPerBlock, 1U},
                .shared_memory_bytes = 0U},
            backend::cuda_internal::CudaAddress<T>(args.input),
            backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids),
            backend::cuda_internal::CudaAddress<uint8_t>(args.gate_weight),
            backend::cuda_internal::CudaAddress<float>(args.gate_scales),
            backend::cuda_internal::CudaAddress<uint8_t>(args.up_weight),
            backend::cuda_internal::CudaAddress<float>(args.up_scales), args.token_count,
            args.top_k, args.hidden_size, args.intermediate_size,
            backend::cuda_internal::CudaAddress<float>(args.intermediate)),
        false);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_MoeNvfp4DownAccum",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
            "omni_runtime::kernels::moe_kernel::MoeNvfp4DownAccumImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>(args.token_count), phase2_y, 1U},
            .block_dim = {32U, kWarpsPerBlock, 1U},
            .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<float>(args.intermediate),
        backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids),
        backend::cuda_internal::CudaAddress<float>(args.expert_weights),
        backend::cuda_internal::CudaAddress<uint8_t>(args.down_weight),
        backend::cuda_internal::CudaAddress<float>(args.down_scales), args.token_count, args.top_k,
        args.hidden_size, args.intermediate_size,
        backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::SharedExpertGateAdd> final {
  static bool Launch(const backend::SharedExpertGateAdd &args) {
    const uint64_t total = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.routed_output, total, sizeof(T)) ||
                               !backend::HasElements(args.shared_output, total, sizeof(T)) ||
                               !backend::HasElements(args.gate_logit, args.token_count, sizeof(T)) ||
                               !backend::HasElements(args.output, total, sizeof(T)),
                           false, ERROR, "Invalid CUDA SharedExpertGateAdd operation");
    constexpr uint32_t kThreads = 256U;
    const uint32_t blocks = static_cast<uint32_t>((total + kThreads - 1U) / kThreads);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_SharedExpertGateAdd",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/moe/moe_kernel/moe_kernel.cuh",
            "omni_runtime::kernels::moe_kernel::SharedExpertGateAddImpl"),
        backend::KernelLaunchConfig{.grid_dim = {blocks, 1U, 1U},
                                    .block_dim = {kThreads, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.routed_output),
        backend::cuda_internal::CudaAddress<T>(args.shared_output),
        backend::cuda_internal::CudaAddress<T>(args.gate_logit), args.token_count, args.hidden_size,
        backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

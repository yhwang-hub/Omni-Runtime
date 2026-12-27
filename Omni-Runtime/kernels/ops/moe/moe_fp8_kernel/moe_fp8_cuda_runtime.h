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

template <typename T> class MoeFp8FfnKernelRuntime final {
public:
  static bool Validate(const backend::MoeFp8Ffn &args) {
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
            !backend::HasElements(args.input, io_count, sizeof(T)) ||
            !backend::HasElements(args.expert_ids, meta_count, sizeof(int32_t)) ||
            !backend::HasElements(args.expert_weights, meta_count, sizeof(float)) ||
            !backend::HasElements(args.gate_weight, gate_up_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.gate_scales, gate_up_scales, sizeof(float)) ||
            !backend::HasElements(args.up_weight, gate_up_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.up_scales, gate_up_scales, sizeof(float)) ||
            !backend::HasElements(args.down_weight, down_bytes, sizeof(uint8_t)) ||
            !backend::HasElements(args.down_scales, down_scales, sizeof(float)) ||
            !backend::HasElements(args.intermediate, inter_count, sizeof(float)) ||
            !backend::HasElements(args.output, io_count, sizeof(T)),
        false, ERROR, "Invalid CUDA MoeFp8Ffn operation");
    return true;
  }

  static bool Launch(const backend::MoeFp8Ffn &args) {
    OMNI_RETURN_VAL_IF(!Validate(args), false);
    const char *const kHeader = "kernels/ops/moe/moe_fp8_kernel/moe_fp8_kernel.cuh";
    constexpr uint32_t kWarpsPerBlock = 8U;
    const uint32_t phase1_y =
        static_cast<uint32_t>((args.intermediate_size + kWarpsPerBlock - 1U) / kWarpsPerBlock);
    const uint32_t phase2_y =
        static_cast<uint32_t>((args.hidden_size + kWarpsPerBlock - 1U) / kWarpsPerBlock);

    // M = 2..8: Grouped GateUpSwiGLU + deterministic register-pipelined DownAccum
    // (avoids atomicAdd non-determinism and eliminates ZeroAccum/Finalize launches).
    const bool is_grouped_verify =
        args.token_count >= 2 && args.token_count <= 8 && args.token_count * args.top_k <= 64;
    if (is_grouped_verify) {
      backend::DeviceView verify_meta;
      auto &arena = api::KernelWorkspaceArena::DefaultCudaArena();
      if (arena.AcquireWorkspace("moe_fp8_verify_meta", 512U, &verify_meta)) {
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoeFp8BuildGroupMeta",
                CudaKernelRuntime::MakeKernelSource<T>(
                    kHeader, "omni_runtime::kernels::moe_fp8_kernel::MoeFp8BuildGroupMetaImpl"),
                backend::KernelLaunchConfig{.grid_dim = {1U, 1U, 1U},
                                            .block_dim = {64U, 1U, 1U},
                                            .shared_memory_bytes = 0U},
                backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids),
                args.token_count * args.top_k, verify_meta.data) ||
                !CudaKernelRuntime::CompileAndLaunch(
                    "backend_MoeFp8GroupedGateUpSwiGLU",
                    CudaKernelRuntime::MakeKernelSource<T>(
                        kHeader,
                        "omni_runtime::kernels::moe_fp8_kernel::MoeFp8GroupedGateUpSwiGLUImpl"),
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
                    backend::cuda_internal::CudaAddress<float>(args.intermediate)) ||
                !CudaKernelRuntime::CompileAndLaunch(
                    "backend_MoeFp8DownAccum",
                    CudaKernelRuntime::MakeKernelSource<T>(
                        kHeader, "omni_runtime::kernels::moe_fp8_kernel::MoeFp8DownAccumImpl"),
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
                    backend::cuda_internal::CudaAddress<T>(args.output)),
            false);
        return true;
      }
    }

    // M > 8: Expert-grouped Prefill (native FP8 Tensor Core MMA for M >= 64, streaming otherwise).
    const bool is_prefill_grouped = args.token_count > 8 && args.expert_count <= 512 &&
                                    args.token_count * args.top_k <= 8192;
    if (is_prefill_grouped) {
      backend::DeviceView prefill_meta;
      auto &arena = api::KernelWorkspaceArena::DefaultCudaArena();
      const uint64_t alloc_tokens = static_cast<uint64_t>(std::max(512, args.token_count));
      const uint64_t alloc_io_count = alloc_tokens * static_cast<uint64_t>(args.hidden_size);
      if (arena.AcquireWorkspace("moe_fp8_prefill_meta", 71680U, &prefill_meta)) {
        const int32_t total_pairs = args.token_count * args.top_k;
        const uint32_t pair_blocks = static_cast<uint32_t>((total_pairs + 255) / 256);
        const uint32_t exp_blocks = static_cast<uint32_t>((args.expert_count + 255) / 256);
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoeFp8PrefillPrepare",
                CudaKernelRuntime::MakeKernelSource<T>(
                    kHeader, "omni_runtime::kernels::moe_fp8_kernel::MoeFp8PrefillPrepareImpl"),
                backend::KernelLaunchConfig{.grid_dim = {exp_blocks, 1U, 1U},
                                            .block_dim = {256U, 1U, 1U},
                                            .shared_memory_bytes = 0U},
                prefill_meta.data, args.expert_count) ||
                !CudaKernelRuntime::CompileAndLaunch(
                    "backend_MoeFp8PrefillCountAndRank",
                    CudaKernelRuntime::MakeKernelSource<T>(
                        kHeader,
                        "omni_runtime::kernels::moe_fp8_kernel::MoeFp8PrefillCountAndRankImpl"),
                    backend::KernelLaunchConfig{.grid_dim = {pair_blocks, 1U, 1U},
                                                .block_dim = {256U, 1U, 1U},
                                                .shared_memory_bytes = 0U},
                    backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids), total_pairs,
                    prefill_meta.data) ||
                !CudaKernelRuntime::CompileAndLaunch(
                    "backend_MoeFp8PrefillPrefixSum",
                    CudaKernelRuntime::MakeKernelSource<T>(
                        kHeader,
                        "omni_runtime::kernels::moe_fp8_kernel::MoeFp8PrefillPrefixSumImpl"),
                    backend::KernelLaunchConfig{.grid_dim = {1U, 1U, 1U},
                                                .block_dim = {32U, 1U, 1U},
                                                .shared_memory_bytes = 0U},
                    prefill_meta.data, args.expert_count) ||
                !CudaKernelRuntime::CompileAndLaunch(
                    "backend_MoeFp8PrefillScatter",
                    CudaKernelRuntime::MakeKernelSource<T>(
                        kHeader, "omni_runtime::kernels::moe_fp8_kernel::MoeFp8PrefillScatterImpl"),
                    backend::KernelLaunchConfig{.grid_dim = {pair_blocks, 1U, 1U},
                                                .block_dim = {256U, 1U, 1U},
                                                .shared_memory_bytes = 0U},
                    backend::cuda_internal::CudaAddress<int32_t>(args.expert_ids), total_pairs,
                    prefill_meta.data),
            false);

        const bool use_tensor_mma = args.token_count >= 64 && CudaKernelRuntime::HasTensorMma();
        if (use_tensor_mma) {
          const uint64_t alloc_pairs = alloc_tokens * static_cast<uint64_t>(args.top_k);
          const size_t act_fp8_bytes = alloc_io_count * sizeof(uint8_t);
          const size_t act_scale_bytes =
              static_cast<size_t>(alloc_tokens) * (args.hidden_size / 128) * sizeof(float);
          const size_t inter_fp8_bytes =
              static_cast<size_t>(alloc_pairs) * args.intermediate_size * sizeof(uint8_t);
          const size_t inter_scale_bytes = static_cast<size_t>(alloc_pairs) *
                                           (args.intermediate_size / 128) * sizeof(float);
          const size_t down_slots_bytes =
              static_cast<size_t>(alloc_pairs) * args.hidden_size * sizeof(float);
          backend::DeviceView act_fp8;
          backend::DeviceView act_scales;
          backend::DeviceView inter_fp8;
          backend::DeviceView inter_scales;
          backend::DeviceView prefill_slots;
          if (arena.AcquireWorkspace("moe_fp8_act_q", act_fp8_bytes, &act_fp8) &&
              arena.AcquireWorkspace("moe_fp8_act_s", act_scale_bytes, &act_scales) &&
              arena.AcquireWorkspace("moe_fp8_inter_q", inter_fp8_bytes, &inter_fp8) &&
              arena.AcquireWorkspace("moe_fp8_inter_s", inter_scale_bytes, &inter_scales) &&
              arena.AcquireWorkspace("moe_fp8_prefill_slots", down_slots_bytes, &prefill_slots)) {
            const bool is_gu_aligned =
                ((reinterpret_cast<uintptr_t>(
                      backend::cuda_internal::CudaAddress<uint8_t>(args.gate_weight)) |
                  reinterpret_cast<uintptr_t>(
                      backend::cuda_internal::CudaAddress<uint8_t>(args.up_weight))) &
                 15U) == 0U;
            const bool is_down_aligned =
                (reinterpret_cast<uintptr_t>(
                     backend::cuda_internal::CudaAddress<uint8_t>(args.down_weight)) &
                 15U) == 0U;
            OMNI_RETURN_VAL_IF(
                !CudaKernelRuntime::CompileAndLaunch(
                    "backend_MoeFp8QuantizeTokens",
                    CudaKernelRuntime::MakeKernelSource<T>(
                        kHeader, "omni_runtime::kernels::moe_fp8_kernel::MoeFp8QuantizeRowsImpl"),
                    backend::KernelLaunchConfig{
                        .grid_dim = {static_cast<uint32_t>((args.hidden_size / 128 + 7) / 8),
                                     static_cast<uint32_t>(args.token_count), 1U},
                        .block_dim = {256U, 1U, 1U},
                        .shared_memory_bytes = 0U},
                    backend::cuda_internal::CudaAddress<T>(args.input), args.hidden_size,
                    act_fp8.data, act_scales.data) ||
                    !CudaKernelRuntime::CompileAndLaunch(
                        "backend_MoeFp8PrefillTensorGateUpSwiGLU",
                        is_gu_aligned
                            ? CudaKernelRuntime::MakeKernelSource<T, 1>(
                                  kHeader,
                                  "omni_runtime::kernels::moe_fp8_kernel::"
                                  "MoeFp8PrefillTensorGateUpSwiGLUImpl")
                            : CudaKernelRuntime::MakeKernelSource<T, 0>(
                                  kHeader,
                                  "omni_runtime::kernels::moe_fp8_kernel::"
                                  "MoeFp8PrefillTensorGateUpSwiGLUImpl"),
                        backend::KernelLaunchConfig{
                            .grid_dim = {static_cast<uint32_t>(args.intermediate_size / 64),
                                         static_cast<uint32_t>(args.expert_count), 1U},
                            .block_dim = {128U, 1U, 1U},
                            .shared_memory_bytes = 0U},
                        static_cast<const void *>(act_fp8.data),
                        static_cast<const void *>(act_scales.data),
                        static_cast<const void *>(prefill_meta.data),
                        backend::cuda_internal::CudaAddress<uint8_t>(args.gate_weight),
                        backend::cuda_internal::CudaAddress<float>(args.gate_scales),
                        backend::cuda_internal::CudaAddress<uint8_t>(args.up_weight),
                        backend::cuda_internal::CudaAddress<float>(args.up_scales), args.top_k,
                        args.hidden_size, args.intermediate_size,
                        backend::cuda_internal::CudaAddress<float>(args.intermediate)) ||
                    !CudaKernelRuntime::CompileAndLaunch(
                        "backend_MoeFp8QuantizeInter",
                        CudaKernelRuntime::MakeKernelSource<float>(
                            kHeader,
                            "omni_runtime::kernels::moe_fp8_kernel::MoeFp8QuantizeRowsImpl"),
                        backend::KernelLaunchConfig{
                            .grid_dim = {static_cast<uint32_t>(
                                             (args.intermediate_size / 128 + 7) / 8),
                                         static_cast<uint32_t>(total_pairs), 1U},
                            .block_dim = {256U, 1U, 1U},
                            .shared_memory_bytes = 0U},
                        backend::cuda_internal::CudaAddress<float>(args.intermediate),
                        args.intermediate_size, inter_fp8.data, inter_scales.data) ||
                    !CudaKernelRuntime::CompileAndLaunch(
                        "backend_MoeFp8PrefillTensorDown",
                        is_down_aligned
                            ? CudaKernelRuntime::MakeKernelSource<T, 1>(
                                  kHeader,
                                  "omni_runtime::kernels::moe_fp8_kernel::"
                                  "MoeFp8PrefillTensorDownImpl")
                            : CudaKernelRuntime::MakeKernelSource<T, 0>(
                                  kHeader,
                                  "omni_runtime::kernels::moe_fp8_kernel::"
                                  "MoeFp8PrefillTensorDownImpl"),
                        backend::KernelLaunchConfig{
                            .grid_dim = {static_cast<uint32_t>(args.hidden_size / 64),
                                         static_cast<uint32_t>(args.expert_count), 1U},
                            .block_dim = {128U, 1U, 1U},
                            .shared_memory_bytes = 0U},
                        static_cast<const void *>(inter_fp8.data),
                        static_cast<const void *>(inter_scales.data),
                        static_cast<const void *>(prefill_meta.data),
                        backend::cuda_internal::CudaAddress<float>(args.expert_weights),
                        backend::cuda_internal::CudaAddress<uint8_t>(args.down_weight),
                        backend::cuda_internal::CudaAddress<float>(args.down_scales), args.top_k,
                        args.hidden_size, args.intermediate_size, prefill_slots.data) ||
                    !CudaKernelRuntime::CompileAndLaunch(
                        "backend_MoeFp8ReducePrefillSlots",
                        CudaKernelRuntime::MakeKernelSource<T>(
                            kHeader,
                            "omni_runtime::kernels::moe_fp8_kernel::MoeFp8ReducePrefillSlotsImpl"),
                        backend::KernelLaunchConfig{
                            .grid_dim = {static_cast<uint32_t>((args.hidden_size + 255) / 256),
                                         static_cast<uint32_t>(args.token_count), 1U},
                            .block_dim = {256U, 1U, 1U},
                            .shared_memory_bytes = 0U},
                        static_cast<const void *>(prefill_slots.data), args.token_count, args.top_k,
                        args.hidden_size, backend::cuda_internal::CudaAddress<T>(args.output)),
                false);
            return true;
          }
        }

        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "backend_MoeFp8PrefillStreamGateUpSwiGLU",
                CudaKernelRuntime::MakeKernelSource<T>(
                    kHeader,
                    "omni_runtime::kernels::moe_fp8_kernel::MoeFp8PrefillStreamGateUpSwiGLUImpl"),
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
                backend::cuda_internal::CudaAddress<float>(args.intermediate)) ||
                !CudaKernelRuntime::CompileAndLaunch(
                    "backend_MoeFp8DownAccum",
                    CudaKernelRuntime::MakeKernelSource<T>(
                        kHeader, "omni_runtime::kernels::moe_fp8_kernel::MoeFp8DownAccumImpl"),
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
                    backend::cuda_internal::CudaAddress<T>(args.output)),
            false);
        return true;
      }
    }

    // M = 1 (or fallback): Direct high-bandwidth streaming GateUp + DownAccum.
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "backend_MoeFp8GateUpSwiGLU",
            CudaKernelRuntime::MakeKernelSource<T>(
                kHeader, "omni_runtime::kernels::moe_fp8_kernel::MoeFp8GateUpSwiGLUImpl"),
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
        "backend_MoeFp8DownAccum",
        CudaKernelRuntime::MakeKernelSource<T>(
            kHeader, "omni_runtime::kernels::moe_fp8_kernel::MoeFp8DownAccumImpl"),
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

template <typename T> struct CudaOperator<T, backend::MoeFp8Ffn> final {
  static bool Launch(const backend::MoeFp8Ffn &args) {
    return MoeFp8FfnKernelRuntime<T>::Launch(args);
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

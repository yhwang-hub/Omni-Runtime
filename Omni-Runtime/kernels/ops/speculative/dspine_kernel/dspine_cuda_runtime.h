#pragma once

#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <typename T> struct CudaOperator<T, backend::DSpineTapCopy> final {
  static bool Launch(const backend::DSpineTapCopy &args) {
    const auto *const input = backend::cuda_internal::CudaAddress<const T>(args.input);
    auto *const output = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.output);
    OMNI_RETURN_VAL_IF_LOG(input == nullptr || output == nullptr || args.token_count <= 0 ||
                               args.hidden_size <= 0 || args.tap_count <= 0 ||
                               args.tap_index < 0 || args.tap_index >= args.tap_count,
                           false, ERROR, "Invalid DSpineTapCopy arguments");
    const uint64_t total = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_tap_copy",
        CudaKernelRuntime::MakeKernelSource<T>("kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
                                               "omni_runtime::kernels::dspine_kernel::TapCopyImpl"),
        {.grid_dim = {static_cast<uint32_t>((total + 255U) / 256U), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        input, output, args.token_count, args.hidden_size, args.tap_index, args.tap_count);
  }
};

template <typename T> struct CudaOperator<T, backend::DSpineFillBlockIds> final {
  static bool Launch(const backend::DSpineFillBlockIds &args) {
    const auto *const anchor = backend::cuda_internal::CudaAddress<const int32_t>(args.anchor_token);
    auto *const output = backend::cuda_internal::CudaAddress<int32_t>(args.output);
    OMNI_RETURN_VAL_IF_LOG(anchor == nullptr || output == nullptr || args.block_size <= 0 ||
                               args.block_size > 32,
                           false, ERROR, "Invalid DSpineFillBlockIds arguments");
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_fill_block_ids",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
            "omni_runtime::kernels::dspine_kernel::FillBlockIdsImpl"),
        {.grid_dim = {1U, 1U, 1U}, .block_dim = {32U, 1U, 1U}, .shared_memory_bytes = 0U}, anchor,
        output, args.block_size, args.mask_token_id);
  }
};

template <typename T> struct CudaOperator<T, backend::DSpineContextRopeCache> final {
  static bool Launch(const backend::DSpineContextRopeCache &args) {
    const auto *const key = backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.key);
    const auto *const value =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.value);
    const auto *const weight = backend::cuda_internal::CudaAddress<const float>(args.key_weight);
    const auto *const pos = backend::cuda_internal::CudaAddress<const int32_t>(args.ring_position);
    auto *const k_cache = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.key_cache);
    auto *const v_cache = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.value_cache);
    OMNI_RETURN_VAL_IF_LOG(key == nullptr || value == nullptr || weight == nullptr ||
                               pos == nullptr || k_cache == nullptr || v_cache == nullptr ||
                               args.token_count <= 0 || args.kv_heads <= 0 || args.head_dim <= 0 ||
                               args.sliding_window <= 0,
                           false, ERROR, "Invalid DSpineContextRopeCache arguments");
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_context_rope_cache",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
            "omni_runtime::kernels::dspine_kernel::ContextRopeCacheImpl"),
        {.grid_dim = {static_cast<uint32_t>(args.token_count),
                      static_cast<uint32_t>(args.kv_heads), 1U},
         .block_dim = {32U, 1U, 1U},
         .shared_memory_bytes = 0U},
        key, value, weight, pos, k_cache, v_cache, args.token_count, args.kv_heads, args.head_dim,
        args.sliding_window, args.epsilon, args.frequency_base);
  }
};

template <typename T> struct CudaOperator<T, backend::DSpineDraftAttention> final {
  static bool Launch(const backend::DSpineDraftAttention &args) {
    auto *const query = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.query);
    auto *const key = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.key);
    const auto *const value =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.value);
    const auto *const q_weight =
        backend::cuda_internal::CudaAddress<const float>(args.query_weight);
    const auto *const k_weight = backend::cuda_internal::CudaAddress<const float>(args.key_weight);
    const auto *const k_cache =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.key_cache);
    const auto *const v_cache =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.value_cache);
    const auto *const pos = backend::cuda_internal::CudaAddress<const int32_t>(args.ring_position);
    auto *const output = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.output);
    OMNI_RETURN_VAL_IF_LOG(query == nullptr || key == nullptr || value == nullptr ||
                               q_weight == nullptr || k_weight == nullptr || k_cache == nullptr ||
                               v_cache == nullptr || pos == nullptr || output == nullptr ||
                               args.block_size <= 0 || args.query_heads <= 0 ||
                               args.kv_heads <= 0 || args.head_dim != 128 ||
                               args.sliding_window <= 0,
                           false, ERROR, "Invalid DSpineDraftAttention arguments");
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "dspine_draft_qk_norm_rope",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
                "omni_runtime::kernels::dspine_kernel::DraftQkNormRopeImpl"),
            {.grid_dim = {static_cast<uint32_t>(args.block_size),
                          static_cast<uint32_t>(args.query_heads + args.kv_heads), 1U},
             .block_dim = {32U, 1U, 1U},
             .shared_memory_bytes = 0U},
            query, key, q_weight, k_weight, pos, args.block_size, args.query_heads, args.kv_heads,
            args.head_dim, args.epsilon, args.frequency_base),
        false);
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_draft_sliding_attention",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
            "omni_runtime::kernels::dspine_kernel::DraftSlidingAttentionImpl"),
        {.grid_dim = {static_cast<uint32_t>(args.block_size),
                      static_cast<uint32_t>(args.query_heads), 1U},
         .block_dim = {128U, 1U, 1U},
         .shared_memory_bytes = 0U},
        query, key, value, k_cache, v_cache, pos, args.block_size, args.query_heads, args.kv_heads,
        args.head_dim, args.sliding_window, output);
  }
};

template <typename T> struct CudaOperator<T, backend::DSpineBridgeNorm> final {
  static bool Launch(const backend::DSpineBridgeNorm &args) {
    const auto *const input =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.input);
    auto *const output = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.output);
    auto *const rms_out =
        args.rms_output.IsValid() ? backend::cuda_internal::CudaAddress<float>(args.rms_output)
                                  : nullptr;
    OMNI_RETURN_VAL_IF_LOG(input == nullptr || output == nullptr || args.rows <= 0 ||
                               args.width <= 0,
                           false, ERROR, "Invalid DSpineBridgeNorm arguments");
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_bridge_norm",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
            "omni_runtime::kernels::dspine_kernel::BridgeNormImpl"),
        {.grid_dim = {static_cast<uint32_t>(args.rows), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        input, output, rms_out, args.rows, args.width, args.epsilon, args.is_code_scale);
  }
};

template <typename T> struct CudaOperator<T, backend::DSpineBridgeGate> final {
  static bool Launch(const backend::DSpineBridgeGate &args) {
    const auto *const packed =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.packed);
    const auto *const tsv = backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.tsv);
    const auto *const anchor =
        backend::cuda_internal::CudaAddress<const int32_t>(args.anchor_token);
    const auto *const bias = backend::cuda_internal::CudaAddress<const float>(args.gate_bias);
    auto *const output = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.output);
    OMNI_RETURN_VAL_IF_LOG(packed == nullptr || tsv == nullptr || anchor == nullptr ||
                               bias == nullptr || output == nullptr || args.block_size <= 0 ||
                               args.rank <= 0,
                           false, ERROR, "Invalid DSpineBridgeGate arguments");
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_bridge_gate",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
            "omni_runtime::kernels::dspine_kernel::BridgeGateImpl"),
        {.grid_dim = {static_cast<uint32_t>(args.block_size),
                      static_cast<uint32_t>((args.rank + 255) / 256), 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        packed, tsv, anchor, bias, output, args.block_size, args.rank);
  }
};

template <typename T> struct CudaOperator<T, backend::DSpineBridgeResidualNorm> final {
  static bool Launch(const backend::DSpineBridgeResidualNorm &args) {
    const auto *const raw = backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.raw);
    const auto *const rms = backend::cuda_internal::CudaAddress<const float>(args.rms);
    const auto *const delta =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.delta);
    const auto *const norm_w = backend::cuda_internal::CudaAddress<const float>(args.norm_weight);
    auto *const output = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.output);
    auto *const res_out = args.residual_output.IsValid()
                              ? backend::cuda_internal::CudaAddress<backend::BFloat16>(
                                    args.residual_output)
                              : nullptr;
    auto *const denom_out = args.denom_output.IsValid()
                                ? backend::cuda_internal::CudaAddress<float>(args.denom_output)
                                : nullptr;
    OMNI_RETURN_VAL_IF_LOG(raw == nullptr || rms == nullptr || delta == nullptr ||
                               norm_w == nullptr || output == nullptr || args.block_size <= 0 ||
                               args.hidden_size <= 0,
                           false, ERROR, "Invalid DSpineBridgeResidualNorm arguments");
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_bridge_residual_norm",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
            "omni_runtime::kernels::dspine_kernel::BridgeResidualNormImpl"),
        {.grid_dim = {static_cast<uint32_t>(args.block_size), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        raw, rms, delta, norm_w, output, res_out, denom_out, args.block_size, args.hidden_size,
        args.epsilon);
  }
};

template <typename T> struct CudaOperator<T, backend::DSpineTopkRefine> final {
  static bool Launch(const backend::DSpineTopkRefine &args) {
    const auto *const logits = backend::cuda_internal::CudaAddress<const T>(args.logits);
    const auto *const anchor =
        backend::cuda_internal::CudaAddress<const int32_t>(args.anchor_token);
    const auto *const rms = backend::cuda_internal::CudaAddress<const float>(args.rms);
    const auto *const denom = backend::cuda_internal::CudaAddress<const float>(args.denom);
    const auto *const packed =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.packed);
    const auto *const last_msg =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.last_msg);
    const auto *const tsv = backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.tsv);
    const auto *const tg = backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.tg);
    const auto *const bias = backend::cuda_internal::CudaAddress<const float>(args.gate_bias);
    auto *const chunk_max = backend::cuda_internal::CudaAddress<float>(args.chunk_max_scratch);
    auto *const cand_ids = backend::cuda_internal::CudaAddress<int32_t>(args.cand_ids_scratch);
    auto *const cand_vals = backend::cuda_internal::CudaAddress<float>(args.cand_vals_scratch);
    auto *const output = backend::cuda_internal::CudaAddress<int32_t>(args.output);
    OMNI_RETURN_VAL_IF_LOG(logits == nullptr || anchor == nullptr || rms == nullptr ||
                               denom == nullptr || packed == nullptr || last_msg == nullptr ||
                               tsv == nullptr || tg == nullptr || bias == nullptr ||
                               chunk_max == nullptr || cand_ids == nullptr ||
                               cand_vals == nullptr || output == nullptr || args.block_size <= 1 ||
                               args.vocab_size <= 0 || args.rank <= 0,
                           false, ERROR, "Invalid DSpineTopkRefine arguments");
    const int32_t draft_rows = args.block_size - 1;
    const int32_t num_chunks = (args.vocab_size + 255) / 256;
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "dspine_topk_chunk_max",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
                "omni_runtime::kernels::dspine_kernel::TopkChunkMaxImpl"),
            {.grid_dim = {static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(draft_rows), 1U},
             .block_dim = {256U, 1U, 1U},
             .shared_memory_bytes = 0U},
            logits, chunk_max, draft_rows, args.vocab_size, num_chunks),
        false);
    OMNI_RETURN_VAL_IF(
        !CudaKernelRuntime::CompileAndLaunch(
            "dspine_top16_select",
            CudaKernelRuntime::MakeKernelSource<T>(
                "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
                "omni_runtime::kernels::dspine_kernel::Top16SelectImpl"),
            {.grid_dim = {static_cast<uint32_t>(draft_rows), 1U, 1U},
             .block_dim = {256U, 1U, 1U},
             .shared_memory_bytes = 0U},
            logits, chunk_max, cand_ids, cand_vals, draft_rows, args.vocab_size, num_chunks),
        false);
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_serial_refine",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
            "omni_runtime::kernels::dspine_kernel::SerialRefineImpl"),
        {.grid_dim = {1U, 1U, 1U}, .block_dim = {512U, 1U, 1U}, .shared_memory_bytes = 0U}, anchor,
        rms, denom, packed, last_msg, tsv, tg, bias, cand_ids, cand_vals, args.block_size,
        args.rank, output);
  }
};

template <typename T> struct CudaOperator<T, backend::DSpineBuildTg> final {
  static bool Launch(const backend::DSpineBuildTg &args) {
    const auto *const head_w = backend::cuda_internal::CudaAddress<const uint8_t>(args.head_weight);
    const auto *const norm_w = backend::cuda_internal::CudaAddress<const float>(args.norm_weight);
    const auto *const write_w =
        backend::cuda_internal::CudaAddress<const backend::BFloat16>(args.write_weight);
    auto *const output = backend::cuda_internal::CudaAddress<backend::BFloat16>(args.output);
    OMNI_RETURN_VAL_IF_LOG(head_w == nullptr || norm_w == nullptr || write_w == nullptr ||
                               output == nullptr || args.vocab_size <= 0 ||
                               args.hidden_size <= 0 || args.rank <= 0,
                           false, ERROR, "Invalid DSpineBuildTg arguments");
    return CudaKernelRuntime::CompileAndLaunch(
        "dspine_build_tg",
        CudaKernelRuntime::MakeKernelSource<T>("kernels/ops/speculative/dspine_kernel/dspine_kernel.cuh",
                                               "omni_runtime::kernels::dspine_kernel::BuildTgImpl"),
        {.grid_dim = {static_cast<uint32_t>((args.vocab_size + 7) / 8),
                      static_cast<uint32_t>((args.rank + 15) / 16), 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        head_w, norm_w, write_w, output, args.vocab_size, args.hidden_size, args.rank,
        args.head_weight_type, args.is_soa_head);
  }
};

} // namespace omni_runtime::kernels::runtime

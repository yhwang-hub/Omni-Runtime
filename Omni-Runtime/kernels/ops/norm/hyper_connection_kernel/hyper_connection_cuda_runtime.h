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

template <typename T> struct CudaOperator<T, backend::HyperConnectionExpand> final {
  static bool Launch(const backend::HyperConnectionExpand &args) {
    const uint64_t in_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t out_count = in_count * static_cast<uint64_t>(args.hc_count);
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hc_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.input, in_count, sizeof(T)) ||
                               !backend::HasElements(args.output, out_count, sizeof(T)),
                           false, ERROR, "Invalid CUDA HyperConnectionExpand operation");
    constexpr uint32_t kThreads = 256U;
    const uint32_t blocks = static_cast<uint32_t>((out_count + kThreads - 1U) / kThreads);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_HyperConnectionExpand",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh",
            "omni_runtime::kernels::hyper_connection_kernel::HyperConnectionExpandImpl"),
        backend::KernelLaunchConfig{.grid_dim = {blocks, 1U, 1U},
                                    .block_dim = {kThreads, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.input), args.token_count, args.hc_count,
        args.hidden_size, backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::GroupedRmsNorm> final {
  static bool Launch(const backend::GroupedRmsNorm &args) {
    const uint64_t total =
        static_cast<uint64_t>(args.rows) * args.groups * static_cast<uint64_t>(args.group_size);
    const uint64_t weight_count = static_cast<uint64_t>(args.groups) * args.group_size;
    OMNI_RETURN_VAL_IF_LOG(
        args.rows <= 0 || args.groups <= 0 || args.group_size <= 0 || !std::isfinite(args.epsilon) ||
            args.epsilon <= 0.0F || !backend::HasElements(args.input, total, sizeof(T)) ||
            !backend::HasElements(args.weight, weight_count, sizeof(float)) ||
            !backend::HasElements(args.output, total, sizeof(T)),
        false, ERROR, "Invalid CUDA GroupedRmsNorm operation");
    const bool is_vec =
        (args.group_size % (16 / static_cast<int32_t>(sizeof(T))) == 0) &&
        (reinterpret_cast<uintptr_t>(backend::cuda_internal::CudaAddress<T>(args.input)) % 16U ==
         0U) &&
        (reinterpret_cast<uintptr_t>(backend::cuda_internal::CudaAddress<float>(args.weight)) %
             16U ==
         0U) &&
        (reinterpret_cast<uintptr_t>(backend::cuda_internal::CudaAddress<T>(args.output)) % 16U ==
         0U);
    return CudaKernelRuntime::CompileAndLaunch(
        is_vec ? "backend_GroupedRmsNormVec" : "backend_GroupedRmsNorm",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh",
            is_vec ? "omni_runtime::kernels::hyper_connection_kernel::GroupedRmsNormVecImpl"
                   : "omni_runtime::kernels::hyper_connection_kernel::GroupedRmsNormImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>(args.rows * args.groups), 1U, 1U},
            .block_dim = {256U, 1U, 1U},
            .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.input),
        backend::cuda_internal::CudaAddress<float>(args.weight), args.rows, args.groups,
        args.group_size, args.epsilon, backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::HyperConnectionSiluScale> final {
  static bool LaunchFusedDownSilu(const backend::Linear &down,
                                  const backend::HyperConnectionSiluScale &silu) {
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_FusedHcDownSilu",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh",
            "omni_runtime::kernels::hyper_connection_kernel::FusedHcDownSiluImpl"),
        backend::KernelLaunchConfig{.grid_dim = {static_cast<uint32_t>(down.columns), 1U, 1U},
                                    .block_dim = {256U, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(down.input),
        backend::cuda_internal::CudaAddress<T>(down.weight), down.inner, down.columns,
        silu.scale_factor, backend::cuda_internal::CudaAddress<T>(silu.output));
  }

  static bool Launch(const backend::HyperConnectionSiluScale &args) {
    OMNI_RETURN_VAL_IF_LOG(args.element_count == 0U || !std::isfinite(args.scale_factor) ||
                               !backend::HasElements(args.input, args.element_count, sizeof(T)) ||
                               !backend::HasElements(args.output, args.element_count, sizeof(T)),
                           false, ERROR, "Invalid CUDA HyperConnectionSiluScale operation");
    constexpr uint32_t kThreads = 256U;
    const uint32_t blocks = static_cast<uint32_t>((args.element_count + kThreads - 1U) / kThreads);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_HyperConnectionSiluScale",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh",
            "omni_runtime::kernels::hyper_connection_kernel::HyperConnectionSiluScaleImpl"),
        backend::KernelLaunchConfig{.grid_dim = {blocks, 1U, 1U},
                                    .block_dim = {kThreads, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.input), args.element_count, args.scale_factor,
        backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::HyperConnectionMixReduce> final {
  static bool LaunchFusedUpMixReduce(const backend::Linear &up,
                                     const backend::HyperConnectionMixReduce &mix) {
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_FusedHcUpMixReduce",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh",
            "omni_runtime::kernels::hyper_connection_kernel::FusedHcUpMixReduceImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>((mix.hidden_size + 7) / 8), 1U, 1U},
            .block_dim = {32U, 8U, 1U},
            .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(up.input),
        backend::cuda_internal::CudaAddress<T>(up.weight),
        backend::cuda_internal::CudaAddress<T>(mix.normed), up.inner, mix.hc_count, mix.hidden_size,
        backend::cuda_internal::CudaAddress<T>(mix.output));
  }

  static bool Launch(const backend::HyperConnectionMixReduce &args) {
    const uint64_t out_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t in_count = out_count * static_cast<uint64_t>(args.hc_count);
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hc_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.normed, in_count, sizeof(T)) ||
                               !backend::HasElements(args.weights, in_count, sizeof(T)) ||
                               !backend::HasElements(args.output, out_count, sizeof(T)),
                           false, ERROR, "Invalid CUDA HyperConnectionMixReduce operation");
    constexpr uint32_t kThreads = 256U;
    const uint32_t blocks = static_cast<uint32_t>((out_count + kThreads - 1U) / kThreads);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_HyperConnectionMixReduce",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh",
            "omni_runtime::kernels::hyper_connection_kernel::HyperConnectionMixReduceImpl"),
        backend::KernelLaunchConfig{.grid_dim = {blocks, 1U, 1U},
                                    .block_dim = {kThreads, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.normed),
        backend::cuda_internal::CudaAddress<T>(args.weights), args.token_count, args.hc_count,
        args.hidden_size, backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::HyperConnectionCombine> final {
  static bool Launch(const backend::HyperConnectionCombine &args) {
    const uint64_t block_count = static_cast<uint64_t>(args.token_count) * args.hidden_size;
    const uint64_t stream_count = block_count * static_cast<uint64_t>(args.hc_count);
    const uint64_t inject_count = static_cast<uint64_t>(args.token_count) * args.hc_count;
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.hc_count <= 0 || args.hidden_size <= 0 ||
                               !backend::HasElements(args.residual, stream_count, sizeof(T)) ||
                               !backend::HasElements(args.block_output, block_count, sizeof(T)) ||
                               !backend::HasElements(args.inject, inject_count, sizeof(T)) ||
                               !backend::HasElements(args.output, stream_count, sizeof(T)),
                           false, ERROR, "Invalid CUDA HyperConnectionCombine operation");
    constexpr uint32_t kThreads = 256U;
    const uint32_t blocks = static_cast<uint32_t>((stream_count + kThreads - 1U) / kThreads);
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_HyperConnectionCombine",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh",
            "omni_runtime::kernels::hyper_connection_kernel::HyperConnectionCombineImpl"),
        backend::KernelLaunchConfig{.grid_dim = {blocks, 1U, 1U},
                                    .block_dim = {kThreads, 1U, 1U},
                                    .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<T>(args.residual),
        backend::cuda_internal::CudaAddress<T>(args.block_output),
        backend::cuda_internal::CudaAddress<T>(args.inject), args.token_count, args.hc_count,
        args.hidden_size, backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

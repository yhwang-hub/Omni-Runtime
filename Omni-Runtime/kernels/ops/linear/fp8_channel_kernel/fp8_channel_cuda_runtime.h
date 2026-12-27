#pragma once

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

template <typename T> class Fp8ChannelLinearKernelRuntime final {
public:
  static bool Validate(const backend::Fp8ChannelLinear &args) {
    OMNI_RETURN_VAL_IF_LOG(
        args.rows <= 0 || args.inner <= 0 || args.columns <= 0 ||
            !backend::HasElements(args.input, static_cast<uint64_t>(args.rows) * args.inner,
                                  sizeof(T)) ||
            !backend::HasElements(args.weight, static_cast<uint64_t>(args.columns) * args.inner,
                                  sizeof(uint8_t)) ||
            !backend::HasElements(args.weight_scales, static_cast<uint64_t>(args.columns),
                                  sizeof(float)) ||
            !backend::HasElements(args.output, static_cast<uint64_t>(args.rows) * args.columns,
                                  sizeof(T)),
        false, ERROR, "Invalid CUDA Fp8ChannelLinear operation");
    return true;
  }

  static bool Launch(const backend::Fp8ChannelLinear &args) {
    OMNI_RETURN_VAL_IF(!Validate(args), false);
    const auto *const input = backend::cuda_internal::CudaAddress<const T>(args.input);
    const auto *const weight = backend::cuda_internal::CudaAddress<const uint8_t>(args.weight);
    const auto *const scales = backend::cuda_internal::CudaAddress<const float>(args.weight_scales);
    auto *const output = backend::cuda_internal::CudaAddress<T>(args.output);
    OMNI_RETURN_VAL_IF_LOG(input == nullptr || weight == nullptr || scales == nullptr ||
                               output == nullptr,
                           false, ERROR, "FP8 channel linear device pointer is null");

    const bool is_weight_aligned =
        (reinterpret_cast<uintptr_t>(weight) & 15U) == 0U && (args.inner % 16 == 0);
    if (args.rows <= 8 && args.inner % 16 == 0) {
      return is_weight_aligned ? DispatchStreamGemv<1>(args, input, weight, scales, output)
                               : DispatchStreamGemv<0>(args, input, weight, scales, output);
    }

    if (args.rows > 8 && args.inner % 128 == 0 && CudaKernelRuntime::HasTensorMma()) {
      auto &arena = api::KernelWorkspaceArena::DefaultCudaArena();
      backend::DeviceView act_fp8;
      backend::DeviceView act_scales;
      // Floor at 512 rows so later larger calls never free pointers captured in earlier CUDA Graphs.
      const size_t alloc_rows = static_cast<size_t>(std::max(512, args.rows));
      const size_t act_bytes = alloc_rows * args.inner * sizeof(uint8_t);
      const size_t scale_bytes = alloc_rows * sizeof(float);
      if (arena.AcquireWorkspace("fp8_channel_act_q", act_bytes, &act_fp8) &&
          arena.AcquireWorkspace("fp8_channel_act_s", scale_bytes, &act_scales)) {
        const char *const kHeader =
            "kernels/ops/linear/fp8_channel_kernel/fp8_channel_kernel.cuh";
        OMNI_RETURN_VAL_IF(
            !CudaKernelRuntime::CompileAndLaunch(
                "fp8_channel_quantize_token",
                CudaKernelRuntime::MakeKernelSource<T>(
                    kHeader,
                    "omni_runtime::kernels::fp8_channel_kernel::QuantizePerTokenFp8Impl"),
                backend::KernelLaunchConfig{.grid_dim = {static_cast<uint32_t>(args.rows), 1U, 1U},
                                            .block_dim = {256U, 1U, 1U},
                                            .shared_memory_bytes = 0U},
                input, args.inner, act_fp8.data, act_scales.data),
            false);
        if (args.rows <= 16) {
          return is_weight_aligned
                     ? LaunchTensorGemm<1, 16, 64>(args, static_cast<const uint8_t *>(act_fp8.data),
                                                   static_cast<const float *>(act_scales.data),
                                                   weight, scales, output)
                     : LaunchTensorGemm<0, 16, 64>(args, static_cast<const uint8_t *>(act_fp8.data),
                                                   static_cast<const float *>(act_scales.data),
                                                   weight, scales, output);
        }
        return is_weight_aligned
                   ? LaunchTensorGemm<1, 64, 64>(args, static_cast<const uint8_t *>(act_fp8.data),
                                                 static_cast<const float *>(act_scales.data),
                                                 weight, scales, output)
                   : LaunchTensorGemm<0, 64, 64>(args, static_cast<const uint8_t *>(act_fp8.data),
                                                 static_cast<const float *>(act_scales.data),
                                                 weight, scales, output);
      }
    }

    return CudaKernelRuntime::CompileAndLaunch(
        "fp8_channel_generic",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/linear/fp8_channel_kernel/fp8_channel_kernel.cuh",
            "omni_runtime::kernels::fp8_channel_kernel::Fp8ChannelGenericImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>((args.columns + 7) / 8),
                         static_cast<uint32_t>(args.rows), 1U},
            .block_dim = {256U, 1U, 1U},
            .shared_memory_bytes = 0U},
        input, weight, scales, args.rows, args.inner, args.columns, output);
  }

  static bool LaunchFusedGateUpSwiGlu(const backend::Fp8ChannelLinear &gate,
                                      const backend::Fp8ChannelLinear &up,
                                      const backend::SwiGLU &swiglu) {
    OMNI_RETURN_VAL_IF(!Validate(gate) || !Validate(up) || gate.rows <= 0 || gate.rows > 8 ||
                           gate.inner % 16 != 0,
                       false);
    const auto *const input = backend::cuda_internal::CudaAddress<const T>(gate.input);
    const auto *const gate_weight = backend::cuda_internal::CudaAddress<const uint8_t>(gate.weight);
    const auto *const gate_scales =
        backend::cuda_internal::CudaAddress<const float>(gate.weight_scales);
    const auto *const up_weight = backend::cuda_internal::CudaAddress<const uint8_t>(up.weight);
    const auto *const up_scales =
        backend::cuda_internal::CudaAddress<const float>(up.weight_scales);
    auto *const output = backend::cuda_internal::CudaAddress<T>(swiglu.output);
    OMNI_RETURN_VAL_IF(input == nullptr || gate_weight == nullptr || gate_scales == nullptr ||
                           up_weight == nullptr || up_scales == nullptr || output == nullptr,
                       false);
    const bool is_aligned = ((reinterpret_cast<uintptr_t>(gate_weight) |
                              reinterpret_cast<uintptr_t>(up_weight)) &
                             15U) == 0U;
    return is_aligned
               ? DispatchFusedGateUp<1>(gate, input, gate_weight, gate_scales, up_weight, up_scales,
                                        output)
               : DispatchFusedGateUp<0>(gate, input, gate_weight, gate_scales, up_weight, up_scales,
                                        output);
  }

private:
  template <int32_t kRows, int32_t kIsAligned>
  static bool LaunchStreamGemv(const backend::Fp8ChannelLinear &args, const T *const input,
                               const uint8_t *const weight, const float *const scales,
                               T *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "fp8_channel_stream_gemv",
        CudaKernelRuntime::MakeKernelSource<T, kRows, kIsAligned>(
            "kernels/ops/linear/fp8_channel_kernel/fp8_channel_kernel.cuh",
            "omni_runtime::kernels::fp8_channel_kernel::Fp8ChannelStreamGemvImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>((args.columns + 7) / 8), 1U, 1U},
            .block_dim = {256U, 1U, 1U},
            .shared_memory_bytes = 0U},
        input, weight, scales, args.inner, args.columns, output);
  }

  template <int32_t kIsAligned>
  static bool DispatchStreamGemv(const backend::Fp8ChannelLinear &args, const T *const input,
                                 const uint8_t *const weight, const float *const scales,
                                 T *const output) {
    switch (args.rows) {
      case 1:
        return LaunchStreamGemv<1, kIsAligned>(args, input, weight, scales, output);
      case 2:
        return LaunchStreamGemv<2, kIsAligned>(args, input, weight, scales, output);
      case 3:
        return LaunchStreamGemv<3, kIsAligned>(args, input, weight, scales, output);
      case 4:
        return LaunchStreamGemv<4, kIsAligned>(args, input, weight, scales, output);
      case 5:
        return LaunchStreamGemv<5, kIsAligned>(args, input, weight, scales, output);
      case 6:
        return LaunchStreamGemv<6, kIsAligned>(args, input, weight, scales, output);
      case 7:
        return LaunchStreamGemv<7, kIsAligned>(args, input, weight, scales, output);
      case 8:
        return LaunchStreamGemv<8, kIsAligned>(args, input, weight, scales, output);
      default:
        return false;
    }
  }

  template <int32_t kRows, int32_t kIsAligned>
  static bool LaunchFusedGateUpRows(const backend::Fp8ChannelLinear &gate, const T *const input,
                                    const uint8_t *const gate_weight,
                                    const float *const gate_scales, const uint8_t *const up_weight,
                                    const float *const up_scales, T *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "fp8_channel_gate_up_swiglu",
        CudaKernelRuntime::MakeKernelSource<T, kRows, kIsAligned>(
            "kernels/ops/linear/fp8_channel_kernel/fp8_channel_kernel.cuh",
            "omni_runtime::kernels::fp8_channel_kernel::Fp8ChannelGateUpSwiGluImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>((gate.columns + 7) / 8), 1U, 1U},
            .block_dim = {256U, 1U, 1U},
            .shared_memory_bytes = 0U},
        input, gate_weight, gate_scales, up_weight, up_scales, gate.inner, gate.columns, output);
  }

  template <int32_t kIsAligned>
  static bool DispatchFusedGateUp(const backend::Fp8ChannelLinear &gate, const T *const input,
                                  const uint8_t *const gate_weight, const float *const gate_scales,
                                  const uint8_t *const up_weight, const float *const up_scales,
                                  T *const output) {
    switch (gate.rows) {
      case 1:
        return LaunchFusedGateUpRows<1, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                    up_weight, up_scales, output);
      case 2:
        return LaunchFusedGateUpRows<2, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                    up_weight, up_scales, output);
      case 3:
        return LaunchFusedGateUpRows<3, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                    up_weight, up_scales, output);
      case 4:
        return LaunchFusedGateUpRows<4, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                    up_weight, up_scales, output);
      case 5:
        return LaunchFusedGateUpRows<5, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                    up_weight, up_scales, output);
      case 6:
        return LaunchFusedGateUpRows<6, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                    up_weight, up_scales, output);
      case 7:
        return LaunchFusedGateUpRows<7, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                    up_weight, up_scales, output);
      case 8:
        return LaunchFusedGateUpRows<8, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                    up_weight, up_scales, output);
      default:
        return false;
    }
  }

  template <int32_t kIsAligned, int32_t kBlockM, int32_t kBlockN>
  static bool LaunchTensorGemm(const backend::Fp8ChannelLinear &args,
                               const uint8_t *const activation, const float *const token_scales,
                               const uint8_t *const weight, const float *const scales,
                               T *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "fp8_channel_tensor_gemm",
        CudaKernelRuntime::MakeKernelSource<T, kIsAligned, kBlockM, kBlockN>(
            "kernels/ops/linear/fp8_channel_kernel/fp8_channel_kernel.cuh",
            "omni_runtime::kernels::fp8_channel_kernel::Fp8ChannelTensorGemmImpl"),
        backend::KernelLaunchConfig{
            .grid_dim = {static_cast<uint32_t>((args.columns + kBlockN - 1) / kBlockN),
                         static_cast<uint32_t>((args.rows + kBlockM - 1) / kBlockM), 1U},
            .block_dim = {128U, 1U, 1U},
            .shared_memory_bytes = 0U},
        activation, token_scales, weight, scales, args.rows, args.inner, args.columns, output);
  }
};

template <typename T> struct CudaOperator<T, backend::Fp8ChannelLinear> final {
  static bool Launch(const backend::Fp8ChannelLinear &args) {
    return Fp8ChannelLinearKernelRuntime<T>::Launch(args);
  }

  static bool LaunchFusedGateUpSwiGlu(const backend::Fp8ChannelLinear &gate,
                                      const backend::Fp8ChannelLinear &up,
                                      const backend::SwiGLU &swiglu) {
    return Fp8ChannelLinearKernelRuntime<T>::LaunchFusedGateUpSwiGlu(gate, up, swiglu);
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

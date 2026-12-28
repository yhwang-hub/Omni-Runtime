#pragma once

#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_runtime_utils.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> struct CudaOperator<T, backend::Fp8GemmLinear> final {
  static bool Launch(const backend::Fp8GemmLinear &args, uint8_t *const activation,
                     float *const activation_scales, const bool skip_quantize = false) {
    const auto *const input = backend::cuda_internal::CudaAddress<const T>(args.input);
    const auto *const weight = backend::cuda_internal::CudaAddress<const uint8_t>(args.weight);
    const auto *const scales = backend::cuda_internal::CudaAddress<const float>(args.weight_scales);
    auto *const output = backend::cuda_internal::CudaAddress<T>(args.output);
    OMNI_RETURN_VAL_IF_LOG(input == nullptr || weight == nullptr || scales == nullptr ||
                               output == nullptr || activation == nullptr ||
                               activation_scales == nullptr,
                           false, ERROR, "FP8 GEMM device pointer is null");
    const bool is_weight_aligned = reinterpret_cast<uintptr_t>(weight) % 16U == 0U;
    const bool is_input_aligned = reinterpret_cast<uintptr_t>(input) % 16U == 0U;
    // M=1..8 uses zero-quantization multi-row streaming GEMV for peak memory bandwidth.
    if (args.rows <= 8 && args.inner % 128 == 0 && (sizeof(T) != 2U || is_input_aligned)) {
      return is_weight_aligned ? DispatchStreamGemv<1>(args, input, weight, scales, output)
                               : DispatchStreamGemv<0>(args, input, weight, scales, output);
    }
    OMNI_RETURN_VAL_IF_LOG(!CudaKernelRuntime::HasTensorMma(), false, ERROR,
                           "FP8 GEMM requires CUDA tensor MMA support");
    const std::string include = "kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_kernel.cuh";
    if (!skip_quantize) {
      OMNI_RETURN_VAL_IF(
          !CudaKernelRuntime::CompileAndLaunch(
              "fp8_gemm_quantize",
              CudaKernelRuntime::MakeKernelSource<T>(
                  include, "omni_runtime::kernels::fp8_gemm_kernel::QuantizeActivationFp8Impl"),
              {.grid_dim = {static_cast<uint32_t>((args.inner / 128 + 7) / 8),
                            static_cast<uint32_t>(args.rows), 1U},
               .block_dim = {256U, 1U, 1U},
               .shared_memory_bytes = 0},
              input, args.inner, activation, activation_scales),
          false);
    }
    if (args.rows <= 16) {
      return is_weight_aligned
                 ? LaunchTensorGemm<1, 16, 64>(args, activation, activation_scales, weight, scales,
                                               output)
                 : LaunchTensorGemm<0, 16, 64>(args, activation, activation_scales, weight, scales,
                                               output);
    }
    if (args.rows <= 32) {
      return is_weight_aligned
                 ? LaunchTensorGemm<1, 32, 64>(args, activation, activation_scales, weight, scales,
                                               output)
                 : LaunchTensorGemm<0, 32, 64>(args, activation, activation_scales, weight, scales,
                                               output);
    }
    if (args.rows >= 128 && is_weight_aligned && CudaKernelRuntime::HasSm120()) {
      return LaunchTensorGemm<1, 128, 64>(args, activation, activation_scales, weight, scales,
                                          output);
    }
    return is_weight_aligned
               ? LaunchTensorGemm<1, 64, 64>(args, activation, activation_scales, weight, scales,
                                             output)
               : LaunchTensorGemm<0, 64, 64>(args, activation, activation_scales, weight, scales,
                                             output);
  }

  static bool LaunchFusedGateUpSwiGlu(const backend::Fp8GemmLinear &gate,
                                      const backend::Fp8GemmLinear &up,
                                      const backend::SwiGLU &swiglu) {
    const auto *const input = backend::cuda_internal::CudaAddress<const T>(gate.input);
    const auto *const gate_weight =
        backend::cuda_internal::CudaAddress<const uint8_t>(gate.weight);
    const auto *const gate_scales =
        backend::cuda_internal::CudaAddress<const float>(gate.weight_scales);
    const auto *const up_weight = backend::cuda_internal::CudaAddress<const uint8_t>(up.weight);
    const auto *const up_scales =
        backend::cuda_internal::CudaAddress<const float>(up.weight_scales);
    auto *const output = backend::cuda_internal::CudaAddress<T>(swiglu.output);
    OMNI_RETURN_VAL_IF_LOG(input == nullptr || gate_weight == nullptr || gate_scales == nullptr ||
                               up_weight == nullptr || up_scales == nullptr || output == nullptr,
                           false, ERROR, "Fused FP8 GEMM GateUpSwiGLU pointer is null");
    const bool is_aligned = reinterpret_cast<uintptr_t>(gate_weight) % 16U == 0U &&
                            reinterpret_cast<uintptr_t>(up_weight) % 16U == 0U;
    return is_aligned
               ? DispatchFusedGateUp<1>(gate, input, gate_weight, gate_scales, up_weight, up_scales,
                                        output)
               : DispatchFusedGateUp<0>(gate, input, gate_weight, gate_scales, up_weight, up_scales,
                                        output);
  }

private:
  template <int32_t kIsAligned>
  static bool DispatchFusedGateUp(const backend::Fp8GemmLinear &gate, const T *const input,
                                  const uint8_t *const gate_weight, const float *const gate_scales,
                                  const uint8_t *const up_weight, const float *const up_scales,
                                  T *const output) {
    switch (gate.rows) {
      case 1:
        return LaunchFusedGateUpKernel<1, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                      up_weight, up_scales, output);
      case 2:
        return LaunchFusedGateUpKernel<2, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                      up_weight, up_scales, output);
      case 3:
        return LaunchFusedGateUpKernel<3, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                      up_weight, up_scales, output);
      case 4:
        return LaunchFusedGateUpKernel<4, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                      up_weight, up_scales, output);
      case 5:
        return LaunchFusedGateUpKernel<5, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                      up_weight, up_scales, output);
      case 6:
        return LaunchFusedGateUpKernel<6, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                      up_weight, up_scales, output);
      case 7:
        return LaunchFusedGateUpKernel<7, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                      up_weight, up_scales, output);
      case 8:
        return LaunchFusedGateUpKernel<8, kIsAligned>(gate, input, gate_weight, gate_scales,
                                                      up_weight, up_scales, output);
      default:
        return false;
    }
  }

  template <int32_t kRows, int32_t kIsAligned>
  static bool LaunchFusedGateUpKernel(const backend::Fp8GemmLinear &gate, const T *const input,
                                      const uint8_t *const gate_weight,
                                      const float *const gate_scales,
                                      const uint8_t *const up_weight, const float *const up_scales,
                                      T *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "fp8_gemm_stream_gate_up_swiglu",
        CudaKernelRuntime::MakeKernelSource<T, kRows, kIsAligned>(
            "kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_kernel.cuh",
            "omni_runtime::kernels::fp8_gemm_kernel::Fp8StreamGateUpSwiGluImpl"),
        {.grid_dim = {static_cast<uint32_t>((gate.columns + 7) / 8), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0},
        input, gate_weight, gate_scales, up_weight, up_scales, gate.inner, gate.columns, output);
  }
  template <int32_t kIsAligned>
  static bool DispatchStreamGemv(const backend::Fp8GemmLinear &args, const T *const input,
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
  static bool LaunchStreamGemv(const backend::Fp8GemmLinear &args, const T *const input,
                               const uint8_t *const weight, const float *const scales,
                               T *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "fp8_gemm_stream_gemv",
        CudaKernelRuntime::MakeKernelSource<T, kRows, kIsAligned>(
            "kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_kernel.cuh",
            "omni_runtime::kernels::fp8_gemm_kernel::Fp8StreamGemvImpl"),
        {.grid_dim = {static_cast<uint32_t>((args.columns + 7) / 8), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0},
        input, weight, scales, args.inner, args.columns, output);
  }

  template <int32_t kIsAligned, int32_t kBlockM, int32_t kBlockN>
  static bool LaunchTensorGemm(const backend::Fp8GemmLinear &args, const uint8_t *const activation,
                               const float *const activation_scales, const uint8_t *const weight,
                               const float *const scales, T *const output) {
    constexpr int32_t kSmemBytes = 2 * (kBlockM + kBlockN) * 144;
    constexpr int32_t kDynSmem = kSmemBytes > 48 * 1024 ? kSmemBytes : 0;
    constexpr uint32_t kBlockThreads = kBlockM == 128 ? 256U : 128U;
    return CudaKernelRuntime::CompileAndLaunch(
        "fp8_gemm_tensor",
        CudaKernelRuntime::MakeKernelSource<T, kIsAligned, kBlockM, kBlockN>(
            "kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_kernel.cuh",
            "omni_runtime::kernels::fp8_gemm_kernel::Fp8TensorGemmImpl"),
        {.grid_dim = {static_cast<uint32_t>((args.columns + kBlockN - 1) / kBlockN),
                      static_cast<uint32_t>((args.rows + kBlockM - 1) / kBlockM), 1U},
         .block_dim = {kBlockThreads, 1U, 1U},
         .shared_memory_bytes = kDynSmem},
        activation, activation_scales, weight, scales, args.rows, args.inner, args.columns, output);
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

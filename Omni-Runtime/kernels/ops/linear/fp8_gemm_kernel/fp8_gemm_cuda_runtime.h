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
                     float *const activation_scales) {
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
    if (args.rows <= 16) {
      return is_weight_aligned
                 ? LaunchTensorGemm<1, 16, 64>(args, activation, activation_scales, weight, scales,
                                               output)
                 : LaunchTensorGemm<0, 16, 64>(args, activation, activation_scales, weight, scales,
                                               output);
    }
    return is_weight_aligned
               ? LaunchTensorGemm<1, 64, 64>(args, activation, activation_scales, weight, scales,
                                             output)
               : LaunchTensorGemm<0, 64, 64>(args, activation, activation_scales, weight, scales,
                                             output);
  }

private:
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
    return CudaKernelRuntime::CompileAndLaunch(
        "fp8_gemm_tensor",
        CudaKernelRuntime::MakeKernelSource<T, kIsAligned, kBlockM, kBlockN>(
            "kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_kernel.cuh",
            "omni_runtime::kernels::fp8_gemm_kernel::Fp8TensorGemmImpl"),
        {.grid_dim = {static_cast<uint32_t>((args.columns + kBlockN - 1) / kBlockN),
                      static_cast<uint32_t>((args.rows + kBlockM - 1) / kBlockM), 1U},
         .block_dim = {128U, 1U, 1U},
         .shared_memory_bytes = 0},
        activation, activation_scales, weight, scales, args.rows, args.inner, args.columns, output);
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

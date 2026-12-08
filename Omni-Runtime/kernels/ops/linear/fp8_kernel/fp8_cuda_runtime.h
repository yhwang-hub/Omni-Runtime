#pragma once

#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "kernels/ops/linear/fp8_kernel/fp8_runtime_utils.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <typename T> struct CudaOperator<T, backend::Fp8Linear> final {
  static bool Launch(const backend::Fp8Linear &args, uint8_t *const activation,
                     float *const activation_scales) {
    const auto *const input = backend::cuda_internal::CudaAddress<const T>(args.input);
    const auto *const weight = backend::cuda_internal::CudaAddress<const uint8_t>(args.weight);
    const auto *const scales = backend::cuda_internal::CudaAddress<const float>(args.weight_scales);
    auto *const output = backend::cuda_internal::CudaAddress<T>(args.output);
    OMNI_RETURN_VAL_IF_LOG(input == nullptr || weight == nullptr || scales == nullptr ||
                               output == nullptr || activation == nullptr ||
                               activation_scales == nullptr,
                           false, ERROR, "FP8 device pointer is null");
    const bool is_decode = args.rows <= 8;
    if (is_decode && args.block_reduction_groups == 1 && sizeof(T) == 2U &&
        reinterpret_cast<uintptr_t>(input) % 16U == 0U) {
      const bool is_aligned = reinterpret_cast<uintptr_t>(weight) % 16U == 0U;
      return LaunchFastDecode(args, input, weight, scales, output, is_aligned);
    }
    const int32_t tile_columns = is_decode ? 1 : 32;
    const int32_t tile_rows = args.rows <= 16 ? 16 : 32;
    OMNI_RETURN_VAL_IF_LOG(!is_decode && !CudaKernelRuntime::HasTensorMma(), false, ERROR,
                           "FP8 prefill requires tensor MMA support");
    const std::string include = "kernels/ops/linear/fp8_kernel/fp8_kernel.cuh";
    const std::string quantize = "omni_runtime::kernels::fp8_kernel::QuantizeImpl";
    OMNI_RETURN_VAL_IF(!CudaKernelRuntime::CompileAndLaunch(
                           "fp8_quantize",
                           is_decode ? CudaKernelRuntime::MakeKernelSource<T, 1>(include, quantize)
                                     : CudaKernelRuntime::MakeKernelSource<T, 0>(include, quantize),
                           {.grid_dim = {static_cast<uint32_t>((args.inner / 128 + 7) / 8),
                                         static_cast<uint32_t>(args.rows), 1U},
                            .block_dim = {256U, 1U, 1U},
                            .shared_memory_bytes = 0},
                           input, args.inner, activation, activation_scales),
                       false);
    return CudaKernelRuntime::CompileAndLaunch(
        is_decode ? "fp8_gemv" : "fp8_matmul", MakeSource(args, is_decode),
        {.grid_dim = {static_cast<uint32_t>((args.columns + tile_columns - 1) / tile_columns),
                      static_cast<uint32_t>(is_decode ? args.rows
                                                      : (args.rows + tile_rows - 1) / tile_rows),
                      1U},
         .block_dim = {128U, 1U, 1U},
         .shared_memory_bytes = 0},
        activation, activation_scales, weight, scales, args.rows, args.inner, args.columns,
        args.block_reduction_groups, output);
  }

  static bool LaunchFusedGateUpSwiGlu(const backend::Fp8Linear &gate, const backend::Fp8Linear &up,
                                      const backend::SwiGLU &swiglu) {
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
    const bool is_aligned = (reinterpret_cast<uintptr_t>(gate_weight) |
                             reinterpret_cast<uintptr_t>(up_weight)) %
                                16U ==
                            0U;
    return is_aligned ? DispatchFusedGateUp<1>(gate, input, gate_weight, gate_scales, up_weight,
                                               up_scales, output)
                      : DispatchFusedGateUp<0>(gate, input, gate_weight, gate_scales, up_weight,
                                               up_scales, output);
  }

private:
  template <int32_t kRows, int32_t kIsAligned>
  static bool LaunchFusedGateUpRows(const backend::Fp8Linear &gate, const T *const input,
                                    const uint8_t *const gate_weight,
                                    const float *const gate_scales, const uint8_t *const up_weight,
                                    const float *const up_scales, T *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "fast_fp8_gate_up_swiglu",
        CudaKernelRuntime::MakeKernelSource<T, kRows, kIsAligned>(
            "kernels/ops/linear/fp8_kernel/fp8_kernel.cuh",
            "omni_runtime::kernels::fp8_kernel::FastFp8GateUpSwiGluImpl"),
        {.grid_dim = {static_cast<uint32_t>((gate.columns + 7) / 8), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        input, gate_weight, gate_scales, up_weight, up_scales, gate.inner, gate.columns, output);
  }

  template <int32_t kIsAligned>
  static bool DispatchFusedGateUp(const backend::Fp8Linear &gate, const T *const input,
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

  template <int32_t kRows, int32_t kIsAligned>
  static bool LaunchFastDecodeRows(const backend::Fp8Linear &args, const T *const input,
                                   const uint8_t *const weight, const float *const scales,
                                   T *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "fast_fp8_gemv",
        CudaKernelRuntime::MakeKernelSource<T, kRows, kIsAligned>(
            "kernels/ops/linear/fp8_kernel/fp8_kernel.cuh",
            "omni_runtime::kernels::fp8_kernel::FastFp8GemvImpl"),
        {.grid_dim = {static_cast<uint32_t>((args.columns + 7) / 8), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0},
        input, weight, scales, args.inner, args.columns, output);
  }

  template <int32_t kIsAligned>
  static bool DispatchFastDecodeRows(const backend::Fp8Linear &args, const T *const input,
                                     const uint8_t *const weight, const float *const scales,
                                     T *const output) {
    switch (args.rows) {
      case 1:
        return LaunchFastDecodeRows<1, kIsAligned>(args, input, weight, scales, output);
      case 2:
        return LaunchFastDecodeRows<2, kIsAligned>(args, input, weight, scales, output);
      case 3:
        return LaunchFastDecodeRows<3, kIsAligned>(args, input, weight, scales, output);
      case 4:
        return LaunchFastDecodeRows<4, kIsAligned>(args, input, weight, scales, output);
      case 5:
        return LaunchFastDecodeRows<5, kIsAligned>(args, input, weight, scales, output);
      case 6:
        return LaunchFastDecodeRows<6, kIsAligned>(args, input, weight, scales, output);
      case 7:
        return LaunchFastDecodeRows<7, kIsAligned>(args, input, weight, scales, output);
      case 8:
        return LaunchFastDecodeRows<8, kIsAligned>(args, input, weight, scales, output);
      default:
        return false;
    }
  }

  static bool LaunchFastDecode(const backend::Fp8Linear &args, const T *const input,
                               const uint8_t *const weight, const float *const scales,
                               T *const output, const bool is_aligned) {
    return is_aligned ? DispatchFastDecodeRows<1>(args, input, weight, scales, output)
                      : DispatchFastDecodeRows<0>(args, input, weight, scales, output);
  }

  static std::string MakeSource(const backend::Fp8Linear &args, const bool is_decode) {
    return reinterpret_cast<uintptr_t>(
               backend::cuda_internal::CudaAddress<const uint8_t>(args.weight)) %
                       16U ==
                   0U
               ? MakeAlignedSource<1>(args, is_decode)
               : MakeAlignedSource<0>(args, is_decode);
  }

  template <int32_t kIsAligned>
  static std::string MakeAlignedSource(const backend::Fp8Linear &args, const bool is_decode) {
    const std::string include = "kernels/ops/linear/fp8_kernel/fp8_kernel.cuh";
    const std::string kernel = is_decode ? "omni_runtime::kernels::fp8_kernel::GemvImpl"
                                         : "omni_runtime::kernels::fp8_kernel::MatmulImpl";
    if (is_decode) {
      return CudaKernelRuntime::MakeKernelSource<T, kIsAligned>(include, kernel);
    }
    return args.rows <= 16
               ? CudaKernelRuntime::MakeKernelSource<T, kIsAligned, 16>(include, kernel)
               : CudaKernelRuntime::MakeKernelSource<T, kIsAligned, 32>(include, kernel);
  }
};

} // namespace omni_runtime::kernels::runtime

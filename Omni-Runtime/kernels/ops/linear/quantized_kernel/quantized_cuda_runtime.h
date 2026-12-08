#pragma once

#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"
#include "kernels/ops/linear/quantized_kernel/quantized_runtime_utils.h"

namespace omni_runtime::kernels::runtime {
template <typename T> struct CudaOperator<T, backend::QuantizedLinear> final {
  static bool Launch(const backend::QuantizedLinear &args) {
    OMNI_RETURN_VAL_IF_LOG(!ValidateQuantized(args, sizeof(T)), false, ERROR,
                           "Invalid GGUF linear buffers or storage type");
    const T *const input = backend::cuda_internal::CudaAddress<const T>(args.input);
    const uint8_t *const weight = backend::cuda_internal::CudaAddress<const uint8_t>(args.weight);
    T *const output = backend::cuda_internal::CudaAddress<T>(args.output);
    OMNI_RETURN_VAL_IF(input == nullptr || weight == nullptr || output == nullptr, false);
    if (args.activation_scales.IsValid()) {
      return args.weight_type == 8 ? LaunchScaled<8>(args) : LaunchScaled<40>(args);
    }
    if (args.weight_type == 8 && args.inner % 32 == 0 && args.rows >= 1 && args.rows <= 8) {
      const auto launch_q8 = [&]<int32_t kRows>() {
        return CudaKernelRuntime::CompileAndLaunch(
            "gguf_q8_streaming_gemv",
            CudaKernelRuntime::MakeKernelSource<T, kRows>(
                "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh",
                "omni_runtime::kernels::quantized_kernel::Q8StreamingGemvImpl"),
            {.grid_dim = {static_cast<uint32_t>((args.columns + 3) / 4), 1U, 1U},
             .block_dim = {128U, 1U, 1U},
             .shared_memory_bytes = 0},
            input, weight, args.weight_scale, args.inner, args.columns, output);
      };
      switch (args.rows) {
        case 1:
          return launch_q8.template operator()<1>();
        case 2:
          return launch_q8.template operator()<2>();
        case 3:
          return launch_q8.template operator()<3>();
        case 4:
          return launch_q8.template operator()<4>();
        case 5:
          return launch_q8.template operator()<5>();
        case 6:
          return launch_q8.template operator()<6>();
        case 7:
          return launch_q8.template operator()<7>();
        case 8:
          return launch_q8.template operator()<8>();
        default:
          break;
      }
    }
    if (args.rows == 1) {
      return CudaKernelRuntime::CompileAndLaunch(
          "gguf_gemv",
          CudaKernelRuntime::MakeKernelSource<T>(
              "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh",
              "omni_runtime::kernels::quantized_kernel::GemvImpl"),
          {.grid_dim = {static_cast<uint32_t>((args.columns + 7) / 8), 1U, 1U},
           .block_dim = {256U, 1U, 1U},
           .shared_memory_bytes = 0},
          input, weight, args.weight_type, args.weight_scale, args.inner, args.columns, output);
    }
    OMNI_RETURN_VAL_IF_LOG(!CudaKernelRuntime::HasTensorMma(), false, ERROR,
                           "GGUF prefill requires CUDA tensor MMA support");
    return CudaKernelRuntime::CompileAndLaunch(
        "gguf_matmul",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh",
            "omni_runtime::kernels::quantized_kernel::MatmulImpl"),
        {.grid_dim = {static_cast<uint32_t>((args.columns + 63) / 64),
                      static_cast<uint32_t>((args.rows + 63) / 64), 1U},
         .block_dim = {128U, 1U, 1U},
         .shared_memory_bytes = 0},
        input, weight, args.weight_type, args.weight_scale, args.rows, args.inner, args.columns,
        output);
  }

  static bool LaunchFusedGateUpSwiGlu(const backend::QuantizedLinear &gate,
                                      const backend::QuantizedLinear &up,
                                      const backend::SwiGLU &swiglu) {
    OMNI_RETURN_VAL_IF(!ValidateQuantized(gate, sizeof(T)) || !ValidateQuantized(up, sizeof(T)),
                       false);
    const uint8_t *const input = backend::cuda_internal::CudaAddress<const uint8_t>(gate.input);
    const uint8_t *const gate_weight =
        backend::cuda_internal::CudaAddress<const uint8_t>(gate.weight);
    const uint8_t *const up_weight = backend::cuda_internal::CudaAddress<const uint8_t>(up.weight);
    const float *const scales =
        backend::cuda_internal::CudaAddress<const float>(gate.activation_scales);
    T *const output = backend::cuda_internal::CudaAddress<T>(swiglu.output);
    OMNI_RETURN_VAL_IF(input == nullptr || gate_weight == nullptr || up_weight == nullptr ||
                           scales == nullptr || output == nullptr,
                       false);
    switch (gate.rows) {
      case 1:
        return LaunchSoaNvfp4GateUp<1>(input, gate_weight, up_weight, scales, gate.weight_scale,
                                       up.weight_scale, gate.inner, gate.columns, output);
      case 2:
        return LaunchSoaNvfp4GateUp<2>(input, gate_weight, up_weight, scales, gate.weight_scale,
                                       up.weight_scale, gate.inner, gate.columns, output);
      case 3:
        return LaunchSoaNvfp4GateUp<3>(input, gate_weight, up_weight, scales, gate.weight_scale,
                                       up.weight_scale, gate.inner, gate.columns, output);
      case 4:
        return LaunchSoaNvfp4GateUp<4>(input, gate_weight, up_weight, scales, gate.weight_scale,
                                       up.weight_scale, gate.inner, gate.columns, output);
      case 5:
        return LaunchSoaNvfp4GateUp<5>(input, gate_weight, up_weight, scales, gate.weight_scale,
                                       up.weight_scale, gate.inner, gate.columns, output);
      case 6:
        return LaunchSoaNvfp4GateUp<6>(input, gate_weight, up_weight, scales, gate.weight_scale,
                                       up.weight_scale, gate.inner, gate.columns, output);
      case 7:
        return LaunchSoaNvfp4GateUp<7>(input, gate_weight, up_weight, scales, gate.weight_scale,
                                       up.weight_scale, gate.inner, gate.columns, output);
      case 8:
        return LaunchSoaNvfp4GateUp<8>(input, gate_weight, up_weight, scales, gate.weight_scale,
                                       up.weight_scale, gate.inner, gate.columns, output);
      default:
        return false;
    }
  }

private:
  template <int32_t kRows>
  static bool LaunchSoaNvfp4GateUp(const uint8_t *const input, const uint8_t *const gate_weight,
                                   const uint8_t *const up_weight, const float *const scales,
                                   const float gate_scale, const float up_scale,
                                   const int32_t inner, const int32_t columns, T *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "soa_nvfp4_gate_up_swiglu",
        CudaKernelRuntime::MakeKernelSource<T, kRows>(
            "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh",
            "omni_runtime::kernels::quantized_kernel::SoaNvfp4GateUpSwiGluImpl"),
        {.grid_dim = {static_cast<uint32_t>((columns + 7) / 8), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        input, gate_weight, up_weight, scales, gate_scale, up_scale, inner, columns, output);
  }

  template <int32_t kType> static bool LaunchScaled(const backend::QuantizedLinear &args) {
    const float *const scales =
        backend::cuda_internal::CudaAddress<const float>(args.activation_scales);
    OMNI_RETURN_VAL_IF(scales == nullptr, false);
    if (args.is_packed_nvfp4) {
      const bool has_fp4_mma = CudaKernelRuntime::HasSm120();
      if (has_fp4_mma) {
        const int32_t compute_units =
            args.is_ggml_split_k ? CudaKernelRuntime::MultiprocessorCount() : 0;
        OMNI_RETURN_VAL_IF_LOG(args.is_ggml_split_k && compute_units <= 0, false, ERROR,
                               "GGML split-K requires a valid device compute unit count");
        const bool is_split_k = NeedGgmlSplitK(args, compute_units);
        const bool has_small_tile = args.rows <= 16;
        const bool has_two_part_fixup = is_split_k && !has_small_tile && std::is_same_v<T, float> &&
                                        HasAtMostTwoGgmlParts(args, compute_units);
        const int32_t physical_rows = has_small_tile ? 16 : 128;
        const int32_t token_tile = is_split_k ? GgmlTokenTile(args.rows) : physical_rows;
        const int32_t tile_columns = has_small_tile ? 32 : is_split_k ? 64 : 128;
        return CudaKernelRuntime::CompileAndLaunch(
            "gguf_packed_nvfp4",
            is_split_k ? (has_small_tile       ? MakeNvfp4Source<1, 32, 16>(args)
                          : has_two_part_fixup ? MakeNvfp4Source<2, 64, 128>(args)
                                               : MakeNvfp4Source<1, 64, 128>(args))
                       : (has_small_tile ? MakeNvfp4Source<0, 32, 16>(args)
                                         : MakeNvfp4Source<0, 128, 128>(args)),
            {.grid_dim = {static_cast<uint32_t>((args.rows + token_tile - 1) / token_tile),
                          static_cast<uint32_t>((args.columns + tile_columns - 1) / tile_columns),
                          1U},
             .block_dim = {static_cast<uint32_t>(physical_rows * 2), 1U, 1U},
             .shared_memory_bytes = 0},
            backend::cuda_internal::CudaAddress<const uint8_t>(args.input),
            backend::cuda_internal::CudaAddress<const uint8_t>(args.weight), scales,
            args.weight_scale, args.rows, args.inner, args.columns, token_tile,
            is_split_k ? GgmlStreamGroups(args, compute_units) : 0,
            backend::cuda_internal::CudaAddress<T>(args.output));
      }
      return CudaKernelRuntime::CompileAndLaunch(
          "gguf_packed_nvfp4",
          CudaKernelRuntime::MakeKernelSource<T>(
              "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh",
              "omni_runtime::kernels::quantized_kernel::PackedNvfp4GemvImpl"),
          {.grid_dim = {static_cast<uint32_t>((args.columns + 3) / 4),
                        static_cast<uint32_t>(args.rows), 1U},
           .block_dim = {128U, 1U, 1U},
           .shared_memory_bytes = 0},
          backend::cuda_internal::CudaAddress<const uint8_t>(args.input),
          backend::cuda_internal::CudaAddress<const uint8_t>(args.weight), scales,
          args.weight_scale, args.rows, args.inner, args.columns,
          backend::cuda_internal::CudaAddress<T>(args.output));
    }
    if (args.rows <= 8 && args.activation_block_size == 32) {
      if (args.is_soa_weight && args.is_packed_q8 && args.inner % 512 == 0 &&
          reinterpret_cast<uintptr_t>(
              backend::cuda_internal::CudaAddress<const uint8_t>(args.input)) %
                  16U ==
              0U &&
          reinterpret_cast<uintptr_t>(
              backend::cuda_internal::CudaAddress<const uint8_t>(args.weight)) %
                  16U ==
              0U) {
        return DispatchSoaGemv<kType>(args, scales);
      }
      if (args.rows > 1) {
        return DispatchMultiRowGemv<kType>(args, scales);
      }
      if (GgmlGemvWarps(args) == 8 ||
          (kType == 40 && args.is_packed_q8 && args.inner >= 16384 && args.inner % 512 == 0)) {
        return LaunchGemv<kType, 8>(args, scales);
      }
      return LaunchGemv<kType, 4>(args, scales);
    }
    if constexpr (kType == 8) {
      if (args.activation_block_size == 32) {
        const int32_t compute_units =
            args.is_ggml_split_k ? CudaKernelRuntime::MultiprocessorCount() : 0;
        const bool is_split_k = NeedGgmlSplitK(args, compute_units);
        const int32_t token_tile = is_split_k ? GgmlTokenTile(args.rows) : 0;
        const bool has_large_split_tile = is_split_k && token_tile % 64 == 0;
        const int32_t tile_rows = !is_split_k ? 128 : has_large_split_tile ? 64 : 8;
        const int32_t tile_columns = has_large_split_tile ? 64 : 128;
        return CudaKernelRuntime::CompileAndLaunch(
            "gguf_q8_matmul",
            args.is_packed_q8 ? (has_large_split_tile ? MakeQ8Source<2, 1, 64>(args)
                                 : is_split_k         ? MakeQ8Source<1, 1, 128>(args)
                                                      : MakeQ8Source<0, 1, 128>(args))
                              : (has_large_split_tile ? MakeQ8Source<2, 0, 64>(args)
                                 : is_split_k         ? MakeQ8Source<1, 0, 128>(args)
                                                      : MakeQ8Source<0, 0, 128>(args)),
            {.grid_dim = {static_cast<uint32_t>((args.rows + tile_rows - 1) / tile_rows),
                          static_cast<uint32_t>((args.columns + tile_columns - 1) / tile_columns),
                          1U},
             .block_dim = {has_large_split_tile ? 128U : 256U, 1U, 1U},
             .shared_memory_bytes = 0},
            backend::cuda_internal::CudaAddress<const T>(args.input),
            backend::cuda_internal::CudaAddress<const uint8_t>(args.weight), scales,
            args.weight_scale, args.rows, args.inner, args.columns, token_tile,
            is_split_k ? GgmlStreamGroups(args, compute_units) : 0,
            backend::cuda_internal::CudaAddress<T>(args.output));
      }
    }
    return CudaKernelRuntime::CompileAndLaunch(
        "gguf_scaled_matmul",
        CudaKernelRuntime::MakeKernelSource<T, kType>(
            "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh",
            "omni_runtime::kernels::quantized_kernel::ScaledMatmulImpl"),
        {.grid_dim = {static_cast<uint32_t>((args.columns + 63) / 64),
                      static_cast<uint32_t>((args.rows + 63) / 64), 1U},
         .block_dim = {128U, 1U, 1U},
         .shared_memory_bytes = 0},
        backend::cuda_internal::CudaAddress<const T>(args.input),
        backend::cuda_internal::CudaAddress<const uint8_t>(args.weight), scales,
        args.activation_block_size, args.weight_scale, args.rows, args.inner, args.columns,
        backend::cuda_internal::CudaAddress<T>(args.output));
  }

  template <int32_t kMode, int32_t kIsPacked, int32_t kColumns>
  static std::string MakeQ8Source(const backend::QuantizedLinear &args) {
    const bool is_async = kIsPacked != 0 && args.inner % 64 == 0 &&
                          ((reinterpret_cast<uintptr_t>(
                                backend::cuda_internal::CudaAddress<const uint8_t>(args.input)) |
                            reinterpret_cast<uintptr_t>(
                                backend::cuda_internal::CudaAddress<const uint8_t>(args.weight))) %
                               4U ==
                           0U) &&
                          CudaKernelRuntime::HasSm120();
    const std::string include = "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh";
    const std::string kernel = "omni_runtime::kernels::quantized_kernel::Q8MatmulImpl";
    if (args.is_soa_weight) {
      return is_async
                 ? CudaKernelRuntime::MakeKernelSource<T, kMode, kIsPacked, kColumns, 1, 1>(include,
                                                                                            kernel)
                 : CudaKernelRuntime::MakeKernelSource<T, kMode, kIsPacked, kColumns, 0, 1>(include,
                                                                                            kernel);
    }
    return is_async
               ? CudaKernelRuntime::MakeKernelSource<T, kMode, kIsPacked, kColumns, 1, 0>(include,
                                                                                          kernel)
               : CudaKernelRuntime::MakeKernelSource<T, kMode, kIsPacked, kColumns, 0, 0>(include,
                                                                                          kernel);
  }

  template <int32_t kMode, int32_t kColumns, int32_t kRows>
  static std::string MakeNvfp4Source(const backend::QuantizedLinear &args) {
    const bool is_async =
        kRows != 16 && ((reinterpret_cast<uintptr_t>(
                             backend::cuda_internal::CudaAddress<const uint8_t>(args.input)) |
                         reinterpret_cast<uintptr_t>(
                             backend::cuda_internal::CudaAddress<const uint8_t>(args.weight))) %
                            4U ==
                        0U);
    const std::string include = "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh";
    const std::string kernel = "omni_runtime::kernels::quantized_kernel::PackedNvfp4MatmulImpl";
    if (args.is_soa_weight) {
      return is_async
                 ? CudaKernelRuntime::MakeKernelSource<T, kMode, kColumns, kRows, 1, 1>(include,
                                                                                        kernel)
                 : CudaKernelRuntime::MakeKernelSource<T, kMode, kColumns, kRows, 0, 1>(include,
                                                                                        kernel);
    }
    return is_async
               ? CudaKernelRuntime::MakeKernelSource<T, kMode, kColumns, kRows, 1, 0>(include,
                                                                                      kernel)
               : CudaKernelRuntime::MakeKernelSource<T, kMode, kColumns, kRows, 0, 0>(include,
                                                                                      kernel);
  }

  template <int32_t kType, int32_t kRows>
  static bool LaunchSoaGemv(const backend::QuantizedLinear &args, const float *const scales) {
    const std::string include = "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh";
    const std::string kernel =
        kType == 40 ? "omni_runtime::kernels::quantized_kernel::SoaNvfp4GemvImpl"
                    : "omni_runtime::kernels::quantized_kernel::SoaQ8GemvImpl";
    return CudaKernelRuntime::CompileAndLaunch(
        kType == 40 ? "soa_nvfp4_gemv" : "soa_q8_gemv",
        CudaKernelRuntime::MakeKernelSource<T, kRows>(include, kernel),
        {.grid_dim = {static_cast<uint32_t>((args.columns + 7) / 8), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        backend::cuda_internal::CudaAddress<const uint8_t>(args.input),
        backend::cuda_internal::CudaAddress<const uint8_t>(args.weight), scales, args.weight_scale,
        args.inner, args.columns, backend::cuda_internal::CudaAddress<T>(args.output));
  }

  template <int32_t kType>
  static bool DispatchSoaGemv(const backend::QuantizedLinear &args, const float *const scales) {
    switch (args.rows) {
      case 1:
        return LaunchSoaGemv<kType, 1>(args, scales);
      case 2:
        return LaunchSoaGemv<kType, 2>(args, scales);
      case 3:
        return LaunchSoaGemv<kType, 3>(args, scales);
      case 4:
        return LaunchSoaGemv<kType, 4>(args, scales);
      case 5:
        return LaunchSoaGemv<kType, 5>(args, scales);
      case 6:
        return LaunchSoaGemv<kType, 6>(args, scales);
      case 7:
        return LaunchSoaGemv<kType, 7>(args, scales);
      case 8:
        return LaunchSoaGemv<kType, 8>(args, scales);
      default:
        return false;
    }
  }

  template <int32_t kType, int32_t kRows>
  static bool LaunchMultiRowGemv(const backend::QuantizedLinear &args, const float *const scales) {
    constexpr int32_t kWarps = 4;
    constexpr int32_t kColumns = 8 / kWarps;
    const size_t row_bytes =
        kType == 8 ? (static_cast<size_t>(args.inner) / 32U * 34U)
                   : (static_cast<size_t>(args.inner) / 64U * 36U);
    const size_t staged_bytes = row_bytes * kColumns;
    const bool need_stage =
        args.is_packed_q8 && staged_bytes <= 16384U &&
        ((kType == 8 && args.inner % 256 == 0) || (kType == 40 && args.inner % 256 == 0)) &&
        reinterpret_cast<uintptr_t>(
            backend::cuda_internal::CudaAddress<const uint8_t>(args.input)) %
                16U ==
            0U &&
        reinterpret_cast<uintptr_t>(
            backend::cuda_internal::CudaAddress<const uint8_t>(args.weight)) %
                16U ==
            0U &&
        CudaKernelRuntime::HasSm120();
    const std::string include = "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh";
    const std::string kernel = "omni_runtime::kernels::quantized_kernel::MultiRowScaledGemvImpl";
    const std::string source =
        need_stage
            ? CudaKernelRuntime::MakeKernelSource<T, kType, kRows, kWarps, 1, 1>(include, kernel)
        : args.is_packed_q8
            ? CudaKernelRuntime::MakeKernelSource<T, kType, kRows, kWarps, 1, 0>(include, kernel)
            : CudaKernelRuntime::MakeKernelSource<T, kType, kRows, kWarps, 0, 0>(include, kernel);
    return CudaKernelRuntime::CompileAndLaunch(
        "gguf_multi_row_scaled_gemv", source,
        {.grid_dim = {static_cast<uint32_t>((args.columns + kColumns - 1) / kColumns), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = need_stage ? static_cast<int>(staged_bytes) : 0},
        backend::cuda_internal::CudaAddress<const T>(args.input),
        backend::cuda_internal::CudaAddress<const uint8_t>(args.weight), scales, args.weight_scale,
        args.inner, args.columns, backend::cuda_internal::CudaAddress<T>(args.output));
  }

  template <int32_t kType>
  static bool DispatchMultiRowGemv(const backend::QuantizedLinear &args,
                                   const float *const scales) {
    switch (args.rows) {
      case 2:
        return LaunchMultiRowGemv<kType, 2>(args, scales);
      case 3:
        return LaunchMultiRowGemv<kType, 3>(args, scales);
      case 4:
        return LaunchMultiRowGemv<kType, 4>(args, scales);
      case 5:
        return LaunchMultiRowGemv<kType, 5>(args, scales);
      case 6:
        return LaunchMultiRowGemv<kType, 6>(args, scales);
      case 7:
        return LaunchMultiRowGemv<kType, 7>(args, scales);
      case 8:
        return LaunchMultiRowGemv<kType, 8>(args, scales);
      default:
        return false;
    }
  }

  template <int32_t kType, int32_t kWarps>
  static bool LaunchGemv(const backend::QuantizedLinear &args, const float *const scales) {
    OMNI_RETURN_VAL_IF(scales == nullptr || args.activation_block_size != 32, false);
    constexpr int32_t kColumns = 8 / kWarps;
    const size_t row_bytes =
        kType == 8 ? (static_cast<size_t>(args.inner) / 32U * 34U)
                   : (static_cast<size_t>(args.inner) / 64U * 36U);
    const size_t staged_bytes = row_bytes * kColumns;
    const bool need_stage =
        args.is_packed_q8 && args.rows == 1 && args.inner % 256 == 0 && staged_bytes <= 16384U &&
        reinterpret_cast<uintptr_t>(
            backend::cuda_internal::CudaAddress<const uint8_t>(args.input)) %
                16U ==
            0U &&
        reinterpret_cast<uintptr_t>(
            backend::cuda_internal::CudaAddress<const uint8_t>(args.weight)) %
                16U ==
            0U &&
        CudaKernelRuntime::HasSm120();
    const std::string include = "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh";
    const std::string kernel = "omni_runtime::kernels::quantized_kernel::ScaledGemvImpl";
    return CudaKernelRuntime::CompileAndLaunch(
        "gguf_scaled_gemv",
        need_stage ? CudaKernelRuntime::MakeKernelSource<T, kType, kWarps, 1, 1>(include, kernel)
        : args.is_packed_q8
            ? CudaKernelRuntime::MakeKernelSource<T, kType, kWarps, 1, 0>(include, kernel)
            : CudaKernelRuntime::MakeKernelSource<T, kType, kWarps, 0, 0>(include, kernel),
        {.grid_dim = {static_cast<uint32_t>((args.columns + kColumns - 1) / kColumns),
                      static_cast<uint32_t>(args.rows), 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = need_stage ? static_cast<int>(staged_bytes)
                                : !args.is_packed_q8 && args.inner <= 32768
                                    ? static_cast<int>(args.inner)
                                    : 0},
        backend::cuda_internal::CudaAddress<const T>(args.input),
        backend::cuda_internal::CudaAddress<const uint8_t>(args.weight), scales, args.weight_scale,
        args.inner, args.columns, backend::cuda_internal::CudaAddress<T>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::QuantizeActivation> final {
  static bool Launch(const backend::QuantizeActivation &args) {
    OMNI_RETURN_VAL_IF_LOG(!ValidateQuantized(args, sizeof(T)), false, ERROR,
                           "Invalid activation quantization buffers or dimensions");
    OMNI_RETURN_VAL_IF(backend::cuda_internal::CudaAddress<const T>(args.input) == nullptr ||
                           backend::cuda_internal::CudaAddress<T>(args.output) == nullptr ||
                           backend::cuda_internal::CudaAddress<float>(args.scales) == nullptr,
                       false);
    return CudaKernelRuntime::CompileAndLaunch(
        "gguf_quantize_activation",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh",
            "omni_runtime::kernels::quantized_kernel::QuantizeImpl"),
        {.grid_dim = {static_cast<uint32_t>(args.rows), QuantizeColumnGroups(args), 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0},
        backend::cuda_internal::CudaAddress<const T>(args.input), args.weight_type, args.rows,
        args.columns, args.is_decode, args.is_ggml_rounding, args.is_packed_nvfp4,
        args.is_packed_q8, backend::cuda_internal::CudaAddress<T>(args.output),
        backend::cuda_internal::CudaAddress<float>(args.scales));
  }
};

template <typename T> struct CudaOperator<T, backend::QuantizedEmbedding> final {
  static bool Launch(const backend::QuantizedEmbedding &args) {
    OMNI_RETURN_VAL_IF_LOG(!ValidateQuantized(args, sizeof(T)), false, ERROR,
                           "Invalid GGUF embedding buffers or storage type");
    const int32_t *const indices = backend::cuda_internal::CudaAddress<const int32_t>(args.indices);
    const uint8_t *const weight = backend::cuda_internal::CudaAddress<const uint8_t>(args.weight);
    T *const output = backend::cuda_internal::CudaAddress<T>(args.output);
    OMNI_RETURN_VAL_IF(indices == nullptr || weight == nullptr || output == nullptr, false);
    return CudaKernelRuntime::CompileAndLaunch(
        "gguf_embedding",
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/linear/quantized_kernel/quantized_kernel.cuh",
            "omni_runtime::kernels::quantized_kernel::EmbeddingImpl"),
        {.grid_dim = {static_cast<uint32_t>(std::min<uint64_t>(
                          (static_cast<uint64_t>(args.token_count) * args.hidden_size + 255U) /
                              256U,
                          65535U)),
                      1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0},
        indices, weight, args.weight_type, args.token_count, args.hidden_size, args.vocabulary_size,
        output);
  }
};

} // namespace omni_runtime::kernels::runtime

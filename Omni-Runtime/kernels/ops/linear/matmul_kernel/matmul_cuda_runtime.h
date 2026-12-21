#pragma once

#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

#include <cstdint>
#include <algorithm>
#include <string>

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T>
bool IsVectorizedGemv(const void *const input, const void *const weight, const int32_t inner) {
  return inner % (16 / sizeof(T)) == 0 && reinterpret_cast<uintptr_t>(input) % 16U == 0U &&
         reinterpret_cast<uintptr_t>(weight) % 16U == 0U;
}

template <typename T, int32_t kInner> class BlackwellGemvKernelRuntime final {
  static_assert(kInner > 0 && kInner % (16 / sizeof(T)) == 0);

public:
  static bool CompileAndLaunch(const std::string &tag, const void *const input,
                               const void *const weight, const int32_t columns,
                               void *const output) {
    OMNI_RETURN_VAL_IF_LOG(input == nullptr || weight == nullptr || output == nullptr ||
                               columns <= 0 || reinterpret_cast<uintptr_t>(input) % 16U != 0U ||
                               reinterpret_cast<uintptr_t>(weight) % 16U != 0U,
                           false, ERROR, "Invalid aligned Blackwell GEMV inputs");
    if constexpr (kInner >= 2048) {
      if (columns <= 256) {
        return CudaKernelRuntime::CompileAndLaunch(
            tag + "_small_n",
            CudaKernelRuntime::MakeKernelSource<T, kInner>(
                "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
                "omni_runtime::kernels::matmul_kernel::BlackwellSmallNGemvImpl"),
            {.grid_dim = {static_cast<uint32_t>(columns), 1U, 1U},
             .block_dim = {256U, 1U, 1U},
             .shared_memory_bytes = 0},
            static_cast<const T *>(input), static_cast<const T *>(weight), columns,
            static_cast<T *>(output));
      }
    }
    return CudaKernelRuntime::CompileAndLaunch(
        tag,
        CudaKernelRuntime::MakeKernelSource<T, kInner>(
            "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
            "omni_runtime::kernels::matmul_kernel::BlackwellGemvImpl"),
        {.grid_dim = {static_cast<uint32_t>((columns + 3) / 4), 1U, 1U},
         .block_dim = {128U, 1U, 1U},
         .shared_memory_bytes = 0},
        static_cast<const T *>(input), static_cast<const T *>(weight), columns,
        static_cast<T *>(output));
  }
};

template <typename T> class ParallelGemvKernelRuntime final {
public:
  static bool CanCombine(const backend::ParallelLinear &args) {
    const auto &first = args.projections.front();
    const bool is_vectorized =
        IsVectorizedGemv<T>(backend::cuda_internal::CudaAddress<T>(first.input),
                            backend::cuda_internal::CudaAddress<T>(first.weight), first.inner);
    return std::all_of(
        args.projections.begin(), args.projections.end(), [is_vectorized](const auto &projection) {
          return IsVectorizedGemv<T>(backend::cuda_internal::CudaAddress<T>(projection.input),
                                     backend::cuda_internal::CudaAddress<T>(projection.weight),
                                     projection.inner) == is_vectorized;
        });
  }

  static bool CompileAndLaunch(const backend::ParallelLinear &args) {
    const auto &projections = args.projections;
    const auto &first = projections[0];
    const auto &second = projections[1];
    const bool has_third = projections.size() == 3U;
    const auto &third = has_third ? projections[2] : second;
    bool is_vectorized =
        first.inner % (16 / sizeof(T)) == 0 &&
        reinterpret_cast<uintptr_t>(backend::cuda_internal::CudaAddress<T>(first.input)) % 16U ==
            0U;
    uint32_t blocks = 0U;
    for (const auto &projection : projections) {
      is_vectorized =
          is_vectorized &&
          reinterpret_cast<uintptr_t>(backend::cuda_internal::CudaAddress<T>(projection.weight)) %
                  16U ==
              0U;
      blocks += (static_cast<uint32_t>(projection.columns) + 7U) / 8U;
    }
    constexpr const char *kSource = "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh";
    constexpr const char *kEntry = "omni_runtime::kernels::matmul_kernel::ParallelGemvImpl";
    std::string source;
    if (is_vectorized && sizeof(T) == 2U && CudaKernelRuntime::HasSm120() &&
        (first.inner == 2048 || first.inner == 4096 || first.inner == 12288)) {
      source = first.inner == 2048
                   ? CudaKernelRuntime::MakeKernelSource<T, true, 2048>(kSource, kEntry)
               : first.inner == 4096
                   ? CudaKernelRuntime::MakeKernelSource<T, true, 4096>(kSource, kEntry)
                   : CudaKernelRuntime::MakeKernelSource<T, true, 12288>(kSource, kEntry);
    } else {
      source = is_vectorized ? CudaKernelRuntime::MakeKernelSource<T, true, 0>(kSource, kEntry)
                             : CudaKernelRuntime::MakeKernelSource<T, false, 0>(kSource, kEntry);
    }
    return CudaKernelRuntime::CompileAndLaunch(
        "backend_parallel_gemv", source,
        {.grid_dim = {blocks, 1U, 1U}, .block_dim = {256U, 1U, 1U}, .shared_memory_bytes = 0},
        backend::cuda_internal::CudaAddress<T>(first.input),
        backend::cuda_internal::CudaAddress<T>(first.weight), first.columns,
        backend::cuda_internal::CudaAddress<T>(first.output),
        backend::cuda_internal::CudaAddress<T>(second.weight), second.columns,
        backend::cuda_internal::CudaAddress<T>(second.output),
        backend::cuda_internal::CudaAddress<T>(third.weight), has_third ? third.columns : 0,
        backend::cuda_internal::CudaAddress<T>(third.output), first.inner);
  }
};

template <typename T> class MatmulKernelRuntime final {
public:
  struct Args final {
    backend::KernelLaunchConfig options;
    const void *const lhs;
    const void *const rhs;
    int32_t rows;
    int32_t inner;
    int32_t columns;
    void *const output;
  };

  static bool CompileAndLaunch(const std::string &tag, const Args &args) {
    OMNI_RETURN_VAL_IF(args.lhs == nullptr || args.rhs == nullptr || args.output == nullptr, false);
    OMNI_RETURN_VAL_IF_LOG(args.rows <= 0 || args.inner <= 0 || args.columns <= 0, false, ERROR,
                           "Invalid matrix multiplication dimensions");
    const uint32_t tile_columns = args.rows <= 16 ? 16U : 64U;
    const std::string source = args.rows <= 16
                                   ? CudaKernelRuntime::MakeKernelSource<T, 16>(
                                         "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
                                         "omni_runtime::kernels::matmul_kernel::MatmulImpl")
                                   : CudaKernelRuntime::MakeKernelSource<T, 64>(
                                         "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
                                         "omni_runtime::kernels::matmul_kernel::MatmulImpl");
    return CudaKernelRuntime::CompileAndLaunch(
        tag, source,
        {.grid_dim = {(static_cast<uint32_t>(args.columns) + tile_columns - 1U) / tile_columns,
                      (static_cast<uint32_t>(args.rows) + 15U) / 16U, 1U},
         .block_dim = {16U, 16U, 1U},
         .shared_memory_bytes = 0},
        static_cast<const T *>(args.lhs), static_cast<const T *>(args.rhs), args.rows, args.inner,
        args.columns, static_cast<T *>(args.output));
  }
};

template <typename T> class LinearMatmulKernelRuntime final {
public:
  struct Args final {
    backend::KernelLaunchConfig options;
    const void *const lhs;
    const void *const rhs;
    int32_t rows;
    int32_t inner;
    int32_t columns;
    void *const output;
  };

  static bool CompileAndLaunch(const std::string &tag, const Args &args) {
    OMNI_RETURN_VAL_IF(args.lhs == nullptr || args.rhs == nullptr || args.output == nullptr, false);
    OMNI_RETURN_VAL_IF_LOG(args.rows <= 0 || args.inner <= 0 || args.columns <= 0, false, ERROR,
                           "Invalid linear projection dimensions");
    if (args.rows == 1) {
      const bool is_vectorized = IsVectorizedGemv<T>(args.lhs, args.rhs, args.inner);
      if constexpr (sizeof(T) == 2U) {
        if (is_vectorized && CudaKernelRuntime::HasSm120()) {
          switch (args.inner) {
            case 256:
              return BlackwellGemvKernelRuntime<T, 256>::CompileAndLaunch(tag, args.lhs, args.rhs,
                                                                          args.columns,
                                                                          args.output);
            case 512:
              return BlackwellGemvKernelRuntime<T, 512>::CompileAndLaunch(tag, args.lhs, args.rhs,
                                                                          args.columns,
                                                                          args.output);
            case 2048:
              return BlackwellGemvKernelRuntime<T, 2048>::CompileAndLaunch(tag, args.lhs, args.rhs,
                                                                           args.columns,
                                                                           args.output);
            case 3840:
              return BlackwellGemvKernelRuntime<T, 3840>::CompileAndLaunch(tag, args.lhs, args.rhs,
                                                                           args.columns,
                                                                           args.output);
            case 4096:
              return BlackwellGemvKernelRuntime<T, 4096>::CompileAndLaunch(tag, args.lhs, args.rhs,
                                                                           args.columns,
                                                                           args.output);
            case 8192:
              return BlackwellGemvKernelRuntime<T, 8192>::CompileAndLaunch(tag, args.lhs, args.rhs,
                                                                           args.columns,
                                                                           args.output);
            case 9216:
              return BlackwellGemvKernelRuntime<T, 9216>::CompileAndLaunch(tag, args.lhs, args.rhs,
                                                                           args.columns,
                                                                           args.output);
            case 12288:
              return BlackwellGemvKernelRuntime<T, 12288>::CompileAndLaunch(
                  tag, args.lhs, args.rhs, args.columns, args.output);
            default:
              break;
          }
        }
      }
      const std::string source = is_vectorized
                                     ? CudaKernelRuntime::MakeKernelSource<T, true>(
                                           "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
                                           "omni_runtime::kernels::matmul_kernel::LinearGemvImpl")
                                     : CudaKernelRuntime::MakeKernelSource<T, false>(
                                           "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
                                           "omni_runtime::kernels::matmul_kernel::LinearGemvImpl");
      return CudaKernelRuntime::CompileAndLaunch(
          tag, source,
          {.grid_dim = {static_cast<uint32_t>((args.columns + 7) / 8), 1U, 1U},
           .block_dim = {256U, 1U, 1U},
           .shared_memory_bytes = 0},
          static_cast<const T *>(args.lhs), static_cast<const T *>(args.rhs), args.inner,
          args.columns, static_cast<T *>(args.output));
    }
    if (args.rows > 1 && args.rows <= 8 && IsVectorizedGemv<T>(args.lhs, args.rhs, args.inner)) {
      return DispatchMultiRowGemv(tag, args);
    }
    const uint32_t tile_columns = args.rows <= 16 ? 16U : 64U;
    const std::string source = args.rows <= 16
                                   ? CudaKernelRuntime::MakeKernelSource<T, 16>(
                                         "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
                                         "omni_runtime::kernels::matmul_kernel::LinearMatmulImpl")
                                   : CudaKernelRuntime::MakeKernelSource<T, 64>(
                                         "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
                                         "omni_runtime::kernels::matmul_kernel::LinearMatmulImpl");
    return CudaKernelRuntime::CompileAndLaunch(
        tag, source,
        {.grid_dim = {(static_cast<uint32_t>(args.columns) + tile_columns - 1U) / tile_columns,
                      (static_cast<uint32_t>(args.rows) + 15U) / 16U, 1U},
         .block_dim = {16U, 16U, 1U},
         .shared_memory_bytes = 0},
        static_cast<const T *>(args.lhs), static_cast<const T *>(args.rhs), args.rows, args.inner,
        args.columns, static_cast<T *>(args.output));
  }

  static bool LaunchFusedGateUpSwiGlu(const backend::Linear &gate, const backend::Linear &up,
                                      const backend::SwiGLU &swiglu) {
    const void *const input = backend::cuda_internal::CudaAddress<const void>(gate.input);
    const void *const gate_weight = backend::cuda_internal::CudaAddress<const void>(gate.weight);
    const void *const up_weight = backend::cuda_internal::CudaAddress<const void>(up.weight);
    void *const output = backend::cuda_internal::CudaAddress<void>(swiglu.output);
    OMNI_RETURN_VAL_IF(input == nullptr || gate_weight == nullptr || up_weight == nullptr ||
                           output == nullptr,
                       false);
    switch (gate.rows) {
      case 1:
        return LaunchGateUpRows<1>(input, gate_weight, up_weight, gate.inner, gate.columns, output);
      case 2:
        return LaunchGateUpRows<2>(input, gate_weight, up_weight, gate.inner, gate.columns, output);
      case 3:
        return LaunchGateUpRows<3>(input, gate_weight, up_weight, gate.inner, gate.columns, output);
      case 4:
        return LaunchGateUpRows<4>(input, gate_weight, up_weight, gate.inner, gate.columns, output);
      case 5:
        return LaunchGateUpRows<5>(input, gate_weight, up_weight, gate.inner, gate.columns, output);
      case 6:
        return LaunchGateUpRows<6>(input, gate_weight, up_weight, gate.inner, gate.columns, output);
      case 7:
        return LaunchGateUpRows<7>(input, gate_weight, up_weight, gate.inner, gate.columns, output);
      case 8:
        return LaunchGateUpRows<8>(input, gate_weight, up_weight, gate.inner, gate.columns, output);
      default:
        return false;
    }
  }

private:
  template <int32_t kRows>
  static bool LaunchGateUpRows(const void *const input, const void *const gate_weight,
                               const void *const up_weight, const int32_t inner,
                               const int32_t columns, void *const output) {
    return CudaKernelRuntime::CompileAndLaunch(
        "linear_gate_up_swiglu",
        CudaKernelRuntime::MakeKernelSource<T, kRows>(
            "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
            "omni_runtime::kernels::matmul_kernel::LinearGateUpSwiGluImpl"),
        {.grid_dim = {static_cast<uint32_t>((columns + 7) / 8), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0U},
        static_cast<const T *>(input), static_cast<const T *>(gate_weight),
        static_cast<const T *>(up_weight), inner, columns, static_cast<T *>(output));
  }

  template <int32_t kRows>
  static bool LaunchMultiRowGemv(const std::string &tag, const Args &args) {
    if (args.inner >= 2048 && args.columns <= 256) {
      return CudaKernelRuntime::CompileAndLaunch(
          tag + "_multi_row_small_n",
          CudaKernelRuntime::MakeKernelSource<T, kRows>(
              "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
              "omni_runtime::kernels::matmul_kernel::MultiRowSmallNGemvImpl"),
          {.grid_dim = {static_cast<uint32_t>(args.columns), 1U, 1U},
           .block_dim = {256U, 1U, 1U},
           .shared_memory_bytes = 0},
          static_cast<const T *>(args.lhs), static_cast<const T *>(args.rhs), args.inner,
          args.columns, static_cast<T *>(args.output));
    }
    return CudaKernelRuntime::CompileAndLaunch(
        tag + "_multi_row",
        CudaKernelRuntime::MakeKernelSource<T, kRows>(
            "kernels/ops/linear/matmul_kernel/matmul_kernel.cuh",
            "omni_runtime::kernels::matmul_kernel::MultiRowLinearGemvImpl"),
        {.grid_dim = {static_cast<uint32_t>((args.columns + 7) / 8), 1U, 1U},
         .block_dim = {256U, 1U, 1U},
         .shared_memory_bytes = 0},
        static_cast<const T *>(args.lhs), static_cast<const T *>(args.rhs), args.inner,
        args.columns, static_cast<T *>(args.output));
  }

  static bool DispatchMultiRowGemv(const std::string &tag, const Args &args) {
    switch (args.rows) {
      case 2:
        return LaunchMultiRowGemv<2>(tag, args);
      case 3:
        return LaunchMultiRowGemv<3>(tag, args);
      case 4:
        return LaunchMultiRowGemv<4>(tag, args);
      case 5:
        return LaunchMultiRowGemv<5>(tag, args);
      case 6:
        return LaunchMultiRowGemv<6>(tag, args);
      case 7:
        return LaunchMultiRowGemv<7>(tag, args);
      case 8:
        return LaunchMultiRowGemv<8>(tag, args);
      default:
        return false;
    }
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

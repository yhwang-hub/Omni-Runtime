#pragma once

#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> class AntialiasPositionEmbeddingKernelRuntime final {
public:
  struct Args final {
    backend::KernelLaunchConfig options;
    const void *const input;
    const void *const position_weight;
    int32_t grid_height;
    int32_t grid_width;
    int32_t position_grid_size;
    int32_t hidden_size;
    int32_t merge_size;
    void *const output;
  };

  static bool CompileAndLaunch(const std::string &tag, const Args &args) {
    OMNI_RETURN_VAL_IF(args.input == nullptr || args.position_weight == nullptr ||
                           args.output == nullptr,
                       false);
    return CudaKernelRuntime::CompileAndLaunch(
        tag,
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_kernel.cuh",
            "omni_runtime::kernels::antialias_pos_embed_kernel::AntialiasPositionEmbeddingImpl"),
        args.options, static_cast<const T *>(args.input),
        static_cast<const T *>(args.position_weight), args.grid_height, args.grid_width,
        args.position_grid_size, args.hidden_size, args.merge_size, static_cast<T *>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::AntialiasPositionEmbedding> final {
  static bool Launch(const backend::AntialiasPositionEmbedding &args) {
    const int32_t batch_count = args.batch_count > 0 ? args.batch_count : 1;
    const uint64_t patch_count =
        static_cast<uint64_t>(args.grid_height > 0 ? args.grid_height : 0) *
        static_cast<uint64_t>(args.grid_width > 0 ? args.grid_width : 0);
    const uint64_t element_count =
        patch_count * static_cast<uint64_t>(args.hidden_size > 0 ? args.hidden_size : 0) *
        static_cast<uint64_t>(batch_count);
    const uint64_t position_elements =
        static_cast<uint64_t>(args.position_grid_size > 0 ? args.position_grid_size : 0) *
        static_cast<uint64_t>(args.position_grid_size > 0 ? args.position_grid_size : 0) *
        static_cast<uint64_t>(args.hidden_size > 0 ? args.hidden_size : 0);
    OMNI_RETURN_VAL_IF_LOG(
        args.grid_height <= 0 || args.grid_width <= 0 || args.position_grid_size <= 0 ||
            args.hidden_size <= 0 || args.merge_size <= 0 ||
            args.grid_height % args.merge_size != 0 || args.grid_width % args.merge_size != 0 ||
            !backend::HasElements(args.input, element_count, sizeof(T)) ||
            !backend::HasElements(args.position_weight, position_elements, sizeof(T)) ||
            !backend::HasElements(args.output, element_count, sizeof(T)),
        false, ERROR, "Invalid CUDA antialiased position embedding operation");
    return AntialiasPositionEmbeddingKernelRuntime<T>::CompileAndLaunch(
        "backend_AntialiasPositionEmbedding",
        {.options = {.grid_dim = {static_cast<uint32_t>(patch_count),
                                  static_cast<uint32_t>(batch_count), 1U},
                     .block_dim = {256U, 1U, 1U},
                     .shared_memory_bytes = 0},
         .input = backend::cuda_internal::CudaAddress<void>(args.input),
         .position_weight = backend::cuda_internal::CudaAddress<void>(args.position_weight),
         .grid_height = args.grid_height,
         .grid_width = args.grid_width,
         .position_grid_size = args.position_grid_size,
         .hidden_size = args.hidden_size,
         .merge_size = args.merge_size,
         .output = backend::cuda_internal::CudaAddress<void>(args.output)});
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

#pragma once

#include "kernels/ops/vision/vision_encoder_kernel/vision_encoder_cuda_runtime.h"

namespace omni_runtime::kernels::runtime {

template <typename T> struct CudaOperator<T, backend::PatchEmbedding> final {
  static bool Launch(const backend::PatchEmbedding &args) {
    OMNI_RETURN_VAL_IF_LOG(
        args.frames <= 0 || args.height <= 0 || args.width <= 0 || args.channels <= 0 ||
            args.output_channels <= 0 || args.temporal_patch <= 0 || args.spatial_patch <= 0 ||
            args.frames % args.temporal_patch != 0 || args.height % args.spatial_patch != 0 ||
            args.width % args.spatial_patch != 0,
        false, ERROR, "Invalid spatial temporal patch shape");
    const uint64_t count = uint64_t(args.frames / args.temporal_patch) *
                           (args.height / args.spatial_patch) * (args.width / args.spatial_patch) *
                           args.output_channels;
    return VisionPatchEmbedKernelRuntime<T>::CompileAndLaunch(
        "backend_PatchEmbedding",
        {.options = {.grid_dim = {static_cast<uint32_t>(count), 1U, 1U},
                     .block_dim = {256U, 1U, 1U},
                     .shared_memory_bytes = 0},
         .input = backend::cuda_internal::CudaAddress<void>(args.input),
         .weight = backend::cuda_internal::CudaAddress<void>(args.weight),
         .bias = backend::cuda_internal::CudaAddress<void>(args.bias),
         .frames = args.frames,
         .height = args.height,
         .width = args.width,
         .channels = args.channels,
         .output_channels = args.output_channels,
         .temporal_patch = args.temporal_patch,
         .spatial_patch = args.spatial_patch,
         .output = backend::cuda_internal::CudaAddress<void>(args.output)});
  }
};

template <typename T> struct CudaOperator<T, backend::PatchMerge> final {
  static bool Launch(const backend::PatchMerge &args) {
    OMNI_RETURN_VAL_IF_LOG(args.token_count <= 0 || args.grid_width <= 0 || args.hidden_size <= 0 ||
                               args.merge_size <= 0,
                           false, ERROR, "Invalid patch merge dimensions");
    const uint64_t count = uint64_t(args.token_count) * args.hidden_size;
    return VisionMergeKernelRuntime<T>::CompileAndLaunch(
        "backend_PatchMerge",
        {.options = {.grid_dim = {static_cast<uint32_t>((count + 255U) / 256U), 1U, 1U},
                     .block_dim = {256U, 1U, 1U},
                     .shared_memory_bytes = 0},
         .input = backend::cuda_internal::CudaAddress<void>(args.input),
         .token_count = args.token_count,
         .grid_width = args.grid_width,
         .hidden_size = args.hidden_size,
         .merge_size = args.merge_size,
         .output = backend::cuda_internal::CudaAddress<void>(args.output)});
  }
};

} // namespace omni_runtime::kernels::runtime

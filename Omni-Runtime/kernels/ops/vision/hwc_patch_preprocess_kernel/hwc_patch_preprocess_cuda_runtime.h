#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> class HwcPatchPreprocessKernelRuntime final {
public:
  struct Args final {
    backend::KernelLaunchConfig options;
    const void *const source;
    int32_t width_pixels;
    int32_t height_pixels;
    int32_t patch_size;
    int32_t merge_size;
    void *const destination;
  };

  static bool CompileAndLaunch(const std::string &tag, const Args &args) {
    OMNI_RETURN_VAL_IF(args.source == nullptr || args.destination == nullptr, false);
    return CudaKernelRuntime::CompileAndLaunch(
        tag,
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_kernel.cuh",
            "omni_runtime::kernels::hwc_patch_preprocess_kernel::HwcPatchPreprocessImpl"),
        args.options, static_cast<const uint8_t *>(args.source), args.width_pixels,
        args.height_pixels, args.patch_size, args.merge_size, static_cast<T *>(args.destination));
  }
};

template <typename T> struct CudaOperator<T, backend::HwcPatchPreprocess> final {
  static bool Launch(const backend::HwcPatchPreprocess &args) {
    const int32_t batch_count = args.batch_count > 0 ? args.batch_count : 1;
    const uint64_t pixel_count =
        static_cast<uint64_t>(args.width_pixels > 0 ? args.width_pixels : 0) *
        static_cast<uint64_t>(args.height_pixels > 0 ? args.height_pixels : 0);
    const uint64_t total_values = pixel_count * 3U * static_cast<uint64_t>(batch_count);
    const int32_t unit = args.patch_size > 0 && args.merge_size > 0
                             ? args.patch_size * args.merge_size
                             : 0;
    OMNI_RETURN_VAL_IF_LOG(
        args.width_pixels <= 0 || args.height_pixels <= 0 || unit <= 0 ||
            args.width_pixels % unit != 0 || args.height_pixels % unit != 0 ||
            !backend::HasElements(args.source, total_values, sizeof(uint8_t)) ||
            !backend::HasElements(args.destination, total_values, sizeof(T)),
        false, ERROR, "Invalid CUDA HWC patch preprocess operation");
    const uint32_t groups =
        static_cast<uint32_t>(std::min<uint64_t>((pixel_count + 255U) / 256U, 65535U));
    return HwcPatchPreprocessKernelRuntime<T>::CompileAndLaunch(
        "backend_HwcPatchPreprocess",
        {.options = {.grid_dim = {groups, static_cast<uint32_t>(batch_count), 1U},
                     .block_dim = {256U, 1U, 1U},
                     .shared_memory_bytes = 0},
         .source = backend::cuda_internal::CudaAddress<void>(args.source),
         .width_pixels = args.width_pixels,
         .height_pixels = args.height_pixels,
         .patch_size = args.patch_size,
         .merge_size = args.merge_size,
         .destination = backend::cuda_internal::CudaAddress<void>(args.destination)});
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

#pragma once

#include <algorithm>
#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::HwcPatchPreprocess> final {
  static bool Make(const backend::HwcPatchPreprocess &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t pixel_count =
        static_cast<uint64_t>(args.width_pixels > 0 ? args.width_pixels : 0) *
        static_cast<uint64_t>(args.height_pixels > 0 ? args.height_pixels : 0);
    const int32_t unit = args.patch_size > 0 && args.merge_size > 0
                             ? args.patch_size * args.merge_size
                             : 0;
    OMNI_RETURN_VAL_IF_LOG(
        args.width_pixels <= 0 || args.height_pixels <= 0 || unit <= 0 ||
            args.width_pixels % unit != 0 || args.height_pixels % unit != 0 ||
            !backend::HasElements(args.source, pixel_count * 3U, sizeof(uint8_t)) ||
            !backend::HasElements(args.destination, pixel_count * 3U, bytes),
        false, ERROR, "Invalid OpenCL HWC patch preprocess operation");
    const uint64_t groups = std::min<uint64_t>((pixel_count + 255U) / 256U, 65535U);
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_kernel.cl",
                           "HwcPatchPreprocess", groups, 256U, call),
                       false);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::BindOpenCLArguments(
            std::forward_as_tuple(args.source, args.width_pixels, args.height_pixels,
                                  args.patch_size, args.merge_size, args.destination),
            call),
        false);
    return true;
  }
};

} // namespace omni_runtime::kernels::runtime

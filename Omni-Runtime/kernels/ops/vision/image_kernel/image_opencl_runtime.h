#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_define.h"

#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"
#include "kernels/ops/vision/image_kernel/image_resize.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::ImagePatchPreprocess> final {
  static bool Make(const backend::ImagePatchPreprocess &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const int32_t width =
        args.input_width_pixels > 0 ? args.input_width_pixels : args.source_width_pixels;
    const int32_t height =
        args.input_height_pixels > 0 ? args.input_height_pixels : args.source_height_pixels;
    OMNI_RETURN_VAL_IF_LOG(
        args.source_width_pixels <= 0 || args.source_height_pixels <= 0 || args.patch_size <= 0 ||
            width <= 0 || height <= 0 ||
            args.pixel_count != uint64_t(args.source_width_pixels) * args.source_height_pixels ||
            args.source_width_pixels % args.patch_size != 0 ||
            args.source_height_pixels % args.patch_size != 0 || args.input_width_pixels < 0 ||
            args.input_height_pixels < 0 || (args.is_letterbox && args.input_width_pixels == 0) ||
            ((args.input_width_pixels == 0) != (args.input_height_pixels == 0)) ||
            !backend::HasElements(args.source, uint64_t(width) * height * 3U, sizeof(uint8_t)) ||
            !backend::HasElements(args.destination, args.pixel_count * 3U,
                                  backend::ElementBytes(call->type)),
        false, ERROR, "Invalid image preprocessing operation");
    const auto content = ResizeContentSize(width, height, args.source_width_pixels,
                                           args.source_height_pixels, args.is_letterbox);
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/vision/image_kernel/image_kernel.cl", "ImagePatchPreprocess",
                           (args.pixel_count + 255U) / 256U, 256U, call),
                       false);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::BindOpenCLArguments(
            std::forward_as_tuple(args.pixel_count, args.source, args.source_width_pixels,
                                  args.source_height_pixels, args.patch_size, args.destination,
                                  args.input_width_pixels, args.input_height_pixels,
                                  args.is_pillow_resize ? 22 : ResizePrecision(width, content[0]),
                                  args.is_pillow_resize ? 22 : ResizePrecision(height, content[1]),
                                  content[0], content[1]),
            call),
        false);
    return true;
  }
};

} // namespace omni_runtime::kernels::runtime

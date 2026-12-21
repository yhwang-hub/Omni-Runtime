#pragma once

#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::AntialiasPositionEmbedding> final {
  static bool Make(const backend::AntialiasPositionEmbedding &args,
                   backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t patch_count =
        static_cast<uint64_t>(args.grid_height > 0 ? args.grid_height : 0) *
        static_cast<uint64_t>(args.grid_width > 0 ? args.grid_width : 0);
    const uint64_t element_count =
        patch_count * static_cast<uint64_t>(args.hidden_size > 0 ? args.hidden_size : 0);
    const uint64_t position_elements =
        static_cast<uint64_t>(args.position_grid_size > 0 ? args.position_grid_size : 0) *
        static_cast<uint64_t>(args.position_grid_size > 0 ? args.position_grid_size : 0) *
        static_cast<uint64_t>(args.hidden_size > 0 ? args.hidden_size : 0);
    OMNI_RETURN_VAL_IF_LOG(
        args.grid_height <= 0 || args.grid_width <= 0 || args.position_grid_size <= 0 ||
            args.hidden_size <= 0 || args.merge_size <= 0 ||
            args.grid_height % args.merge_size != 0 || args.grid_width % args.merge_size != 0 ||
            !backend::HasElements(args.input, element_count, bytes) ||
            !backend::HasElements(args.position_weight, position_elements, bytes) ||
            !backend::HasElements(args.output, element_count, bytes),
        false, ERROR, "Invalid OpenCL antialiased position embedding operation");
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_kernel.cl",
                           "AntialiasPositionEmbedding", patch_count, 256U, call),
                       false);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::BindOpenCLArguments(
            std::forward_as_tuple(args.input, args.position_weight, args.grid_height,
                                  args.grid_width, args.position_grid_size, args.hidden_size,
                                  args.merge_size, args.output),
            call),
        false);
    return true;
  }
};

} // namespace omni_runtime::kernels::runtime

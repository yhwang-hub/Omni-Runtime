#pragma once

#include <algorithm>
#include <cmath>
#include <tuple>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/backend/backend_opencl_utils.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

namespace omni_runtime::kernels::runtime {

template <> struct OpenCLOperator<backend::FourierActionEmbed> final {
  static bool Make(const backend::FourierActionEmbed &args, backend::OpenCLInvocation *const call) {
    OMNI_RETURN_VAL_IF(call == nullptr, false);
    const size_t bytes = backend::ElementBytes(call->type);
    const uint64_t action_elements =
        static_cast<uint64_t>(std::max(args.num_waypoints, 0)) * std::max(args.action_dim, 0);
    const uint64_t output_elements = static_cast<uint64_t>(std::max(args.num_waypoints, 0)) *
                                     (std::max(args.action_dim, 0) + 1) *
                                     std::max(args.num_fourier_feats, 0);
    OMNI_RETURN_VAL_IF_LOG(
        args.num_waypoints <= 0 || args.action_dim <= 0 || args.num_fourier_feats <= 0 ||
            args.num_fourier_feats % 2 != 0 || !std::isfinite(args.timestep) ||
            !std::isfinite(args.max_freq) || args.max_freq <= 0.0F ||
            !backend::HasElements(args.action, action_elements, bytes) ||
            !backend::HasElements(args.output, output_elements, bytes),
        false, ERROR, "Invalid OpenCL Fourier action embedding operation");
    const uint64_t total_pairs = output_elements / 2U;
    const uint64_t groups = std::min<uint64_t>((total_pairs + 255U) / 256U, 65535U);
    OMNI_RETURN_VAL_IF(!backend::opencl_internal::ConfigureOpenCL(
                           "ops/elementwise/fourier_action_embed_kernel/"
                           "fourier_action_embed_kernel.cl",
                           "FourierActionEmbed", groups, 256U, call),
                       false);
    OMNI_RETURN_VAL_IF(
        !backend::opencl_internal::BindOpenCLArguments(
            std::forward_as_tuple(args.action, args.timestep, args.num_waypoints, args.action_dim,
                                  args.num_fourier_feats, args.max_freq, args.output),
            call),
        false);
    return true;
  }
};

} // namespace omni_runtime::kernels::runtime

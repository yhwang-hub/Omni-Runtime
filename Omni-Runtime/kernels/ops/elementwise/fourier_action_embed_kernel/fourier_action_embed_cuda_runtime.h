#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_cuda_utils.h"
#include "Omni-Runtime/backend/backend_define.h"
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

template <typename T> class FourierActionEmbedKernelRuntime final {
public:
  struct Args final {
    backend::KernelLaunchConfig options;
    const void *const action;
    float timestep;
    int32_t num_waypoints;
    int32_t action_dim;
    int32_t num_fourier_feats;
    float max_freq;
    void *const output;
  };

  static bool CompileAndLaunch(const std::string &tag, const Args &args) {
    OMNI_RETURN_VAL_IF(args.action == nullptr || args.output == nullptr, false);
    return CudaKernelRuntime::CompileAndLaunch(
        tag,
        CudaKernelRuntime::MakeKernelSource<T>(
            "kernels/ops/elementwise/fourier_action_embed_kernel/fourier_action_embed_kernel.cuh",
            "omni_runtime::kernels::fourier_action_embed_kernel::FourierActionEmbedImpl"),
        args.options, static_cast<const T *>(args.action), args.timestep, args.num_waypoints,
        args.action_dim, args.num_fourier_feats, args.max_freq, static_cast<T *>(args.output));
  }
};

template <typename T> struct CudaOperator<T, backend::FourierActionEmbed> final {
  static bool Launch(const backend::FourierActionEmbed &args) {
    const uint64_t action_elements =
        static_cast<uint64_t>(std::max(args.num_waypoints, 0)) * std::max(args.action_dim, 0);
    const uint64_t output_elements = static_cast<uint64_t>(std::max(args.num_waypoints, 0)) *
                                     (std::max(args.action_dim, 0) + 1) *
                                     std::max(args.num_fourier_feats, 0);
    OMNI_RETURN_VAL_IF_LOG(
        args.num_waypoints <= 0 || args.action_dim <= 0 || args.num_fourier_feats <= 0 ||
            args.num_fourier_feats % 2 != 0 || !std::isfinite(args.timestep) ||
            !std::isfinite(args.max_freq) || args.max_freq <= 0.0F ||
            !backend::HasElements(args.action, action_elements, sizeof(T)) ||
            !backend::HasElements(args.output, output_elements, sizeof(T)),
        false, ERROR, "Invalid CUDA Fourier action embedding operation");
    const uint64_t total_pairs = output_elements / 2U;
    const uint32_t groups =
        static_cast<uint32_t>(std::min<uint64_t>((total_pairs + 255U) / 256U, 65535U));
    return FourierActionEmbedKernelRuntime<T>::CompileAndLaunch(
        "backend_FourierActionEmbed",
        {.options = {.grid_dim = {groups, 1U, 1U},
                     .block_dim = {256U, 1U, 1U},
                     .shared_memory_bytes = 0},
         .action = backend::cuda_internal::CudaAddress<void>(args.action),
         .timestep = args.timestep,
         .num_waypoints = args.num_waypoints,
         .action_dim = args.action_dim,
         .num_fourier_feats = args.num_fourier_feats,
         .max_freq = args.max_freq,
         .output = backend::cuda_internal::CudaAddress<void>(args.output)});
  }
};

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

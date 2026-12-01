#pragma once

#include <cstddef>
#include <cstdint>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "Omni-Runtime/backend/backend_define.h"

namespace omni_runtime {
namespace kernels {
namespace runtime {

inline bool ValidateFp8Gemm(const backend::Fp8GemmLinear &args, const size_t scalar_bytes) {
  if (!args.input.IsValid() || !args.weight.IsValid() || !args.weight_scales.IsValid() ||
      !args.output.IsValid() || args.rows <= 0 || args.inner <= 0 || args.columns <= 0 ||
      args.inner % 128 != 0 || args.columns % 128 != 0) {
    return false;
  }
  const uint64_t input_elements = static_cast<uint64_t>(args.rows) * args.inner;
  const uint64_t weight_elements = static_cast<uint64_t>(args.columns) * args.inner;
  const uint64_t scale_elements =
      static_cast<uint64_t>(args.columns / 128) * static_cast<uint64_t>(args.inner / 128);
  const uint64_t output_elements = static_cast<uint64_t>(args.rows) * args.columns;
  return backend::HasElements(args.input, input_elements, scalar_bytes) &&
         backend::HasElements(args.weight, weight_elements, sizeof(uint8_t)) &&
         backend::HasElements(args.weight_scales, scale_elements, sizeof(float)) &&
         backend::HasElements(args.output, output_elements, scalar_bytes);
}

} // namespace runtime
} // namespace kernels
} // namespace omni_runtime

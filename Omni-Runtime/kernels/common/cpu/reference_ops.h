#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "Omni-Runtime/utils/logger.h"

namespace omni_runtime {
namespace kernels {
namespace cpu_reference {

// Pure FP32 reference RMSNorm for multi-backend Golden Truth verification.
inline bool RmsNorm(const float *const input, const float *const weight, const int32_t rows,
                    const int32_t hidden_size, const float epsilon, float *const output) {
  OMNI_RETURN_VAL_IF(input == nullptr || weight == nullptr || output == nullptr || rows <= 0 ||
                         hidden_size <= 0 || epsilon <= 0.0F,
                     false);
  for (int32_t r = 0; r < rows; ++r) {
    const float *const row_in = input + static_cast<size_t>(r) * hidden_size;
    float *const row_out = output + static_cast<size_t>(r) * hidden_size;
    double sq_sum = 0.0;
    for (int32_t d = 0; d < hidden_size; ++d) {
      const double v = static_cast<double>(row_in[d]);
      sq_sum += v * v;
    }
    const double inv_rms =
        1.0 / std::sqrt(sq_sum / static_cast<double>(hidden_size) + static_cast<double>(epsilon));
    for (int32_t d = 0; d < hidden_size; ++d) {
      row_out[d] = static_cast<float>(static_cast<double>(row_in[d]) * inv_rms *
                                      static_cast<double>(weight[d]));
    }
  }
  return true;
}

// Pure FP32 reference SiLU(gate) * up (SwiGLU).
inline bool SwiGLU(const float *const gate, const float *const up, const size_t element_count,
                   float *const output) {
  OMNI_RETURN_VAL_IF(gate == nullptr || up == nullptr || output == nullptr || element_count == 0U,
                     false);
  for (size_t i = 0U; i < element_count; ++i) {
    const float g = gate[i];
    const float silu_g = g / (1.0F + std::exp(-g));
    output[i] = silu_g * up[i];
  }
  return true;
}

// Pure FP32 reference row-wise Softmax.
inline bool Softmax(const float *const input, const int32_t rows, const int32_t columns,
                    float *const output) {
  OMNI_RETURN_VAL_IF(input == nullptr || output == nullptr || rows <= 0 || columns <= 0, false);
  for (int32_t r = 0; r < rows; ++r) {
    const float *const row_in = input + static_cast<size_t>(r) * columns;
    float *const row_out = output + static_cast<size_t>(r) * columns;
    float max_val = -std::numeric_limits<float>::infinity();
    for (int32_t c = 0; c < columns; ++c) {
      max_val = std::max(max_val, row_in[c]);
    }
    double sum = 0.0;
    for (int32_t c = 0; c < columns; ++c) {
      const double e = std::exp(static_cast<double>(row_in[c] - max_val));
      row_out[c] = static_cast<float>(e);
      sum += e;
    }
    const double inv_sum = sum > 0.0 ? (1.0 / sum) : 0.0;
    for (int32_t c = 0; c < columns; ++c) {
      row_out[c] = static_cast<float>(static_cast<double>(row_out[c]) * inv_sum);
    }
  }
  return true;
}

// Pure FP32 reference row-major matrix multiplication: output[M, N] = input[M, K] * weight[N, K]^T.
inline bool Linear(const float *const input, const float *const weight, const int32_t rows,
                   const int32_t inner, const int32_t columns, float *const output) {
  OMNI_RETURN_VAL_IF(input == nullptr || weight == nullptr || output == nullptr || rows <= 0 ||
                         inner <= 0 || columns <= 0,
                     false);
  for (int32_t r = 0; r < rows; ++r) {
    const float *const row_in = input + static_cast<size_t>(r) * inner;
    float *const row_out = output + static_cast<size_t>(r) * columns;
    for (int32_t c = 0; c < columns; ++c) {
      const float *const w_row = weight + static_cast<size_t>(c) * inner;
      double acc = 0.0;
      for (int32_t k = 0; k < inner; ++k) {
        acc += static_cast<double>(row_in[k]) * static_cast<double>(w_row[k]);
      }
      row_out[c] = static_cast<float>(acc);
    }
  }
  return true;
}

} // namespace cpu_reference
} // namespace kernels
} // namespace omni_runtime

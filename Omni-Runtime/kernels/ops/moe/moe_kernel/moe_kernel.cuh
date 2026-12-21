#pragma once
#include <cstdint>

#include <kernels/common/cuda/cuda_primitives.cuh>

namespace omni_runtime {
namespace kernels {
namespace moe_kernel {

using cuda_primitives::LoadStreamingU128;
using cuda_primitives::LoadStreamingU32;

__device__ __forceinline__ float Fp8ScaleHalf(const uint32_t code) {
  return cuda_primitives::DecodeFp8E4M3ScaleHalf(code);
}

__device__ __forceinline__ float Fp4Lut2x(const uint32_t code) {
  return cuda_primitives::DecodeFp4E2M1Double(code & 15U);
}

__device__ __forceinline__ float WarpReduceSum32(const float value) {
  return cuda_primitives::WarpReduceSumFull(value);
}

// Softmax + Top-K router over expert_count (up to 512) experts per token.
// Grid: (token_count, 1, 1), Block: (256, 1, 1).
template <typename T>
__global__ void MoeTopkRouterImpl(const T *const __restrict__ logits, const int32_t token_count,
                                  const int32_t expert_count, const int32_t top_k,
                                  const bool is_renormalize,
                                  int32_t *const __restrict__ expert_ids,
                                  float *const __restrict__ expert_weights) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  if (token >= token_count) {
    return;
  }
  const uint64_t row_base = static_cast<uint64_t>(token) * expert_count;
  __shared__ float probs[512];
  __shared__ float warp_scratch[32];

  float local_max = -1.0e38f;
  for (int32_t e = static_cast<int32_t>(threadIdx.x); e < expert_count;
       e += static_cast<int32_t>(blockDim.x)) {
    const float v = ToFloat(logits[row_base + e]);
    probs[e] = v;
    local_max = fmaxf(local_max, v);
  }
  // Block-wide max reduction.
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, offset));
  }
  if (lane == 0) {
    warp_scratch[warp] = local_max;
  }
  __syncthreads();
  float row_max = (threadIdx.x < (blockDim.x >> 5)) ? warp_scratch[threadIdx.x] : -1.0e38f;
  if (warp == 0) {
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFU, row_max, offset));
    }
    if (lane == 0) {
      warp_scratch[0] = row_max;
    }
  }
  __syncthreads();
  row_max = warp_scratch[0];

  float local_sum = 0.0f;
  for (int32_t e = static_cast<int32_t>(threadIdx.x); e < expert_count;
       e += static_cast<int32_t>(blockDim.x)) {
    const float p = __expf(probs[e] - row_max);
    probs[e] = p;
    local_sum += p;
  }
  const float row_sum = BlockReduceSum(local_sum, warp_scratch);
  const float inv_sum = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
  for (int32_t e = static_cast<int32_t>(threadIdx.x); e < expert_count;
       e += static_cast<int32_t>(blockDim.x)) {
    probs[e] *= inv_sum;
  }
  __syncthreads();

  // Warp-parallel top-k selection (32 threads in warp 0) instead of serial thread-0 scan.
  if (warp == 0) {
    const uint64_t out_base = static_cast<uint64_t>(token) * top_k;
    float weight_sum = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      float best_p = -1.0f;
      int32_t best_e = 0;
      for (int32_t e = lane; e < expert_count; e += 32) {
        const float p = probs[e];
        if (p > best_p) {
          best_p = p;
          best_e = e;
        }
      }
#pragma unroll
      for (int32_t offset = 16; offset > 0; offset >>= 1) {
        const float other_p = __shfl_xor_sync(0xFFFFFFFFU, best_p, offset);
        const int32_t other_e = __shfl_xor_sync(0xFFFFFFFFU, best_e, offset);
        if (other_p > best_p || (other_p == best_p && other_e < best_e)) {
          best_p = other_p;
          best_e = other_e;
        }
      }
      if (lane == 0) {
        expert_ids[out_base + k] = best_e;
        expert_weights[out_base + k] = best_p;
        weight_sum += best_p;
        probs[best_e] = -1.0f;
      }
      __syncwarp();
    }
    if (lane == 0 && is_renormalize && weight_sum > 0.0f) {
      const float inv_w = 1.0f / weight_sum;
      for (int32_t k = 0; k < top_k; ++k) {
        expert_weights[out_base + k] *= inv_w;
      }
    }
  }
}

__device__ __forceinline__ float DotNvfp4SubBlockF32(const uint8_t *const blk, const int32_t sub,
                                                     const float *const x_ptr) {
  const float scale = Fp8ScaleHalf(blk[sub]);
  const uint32_t w0 = LoadStreamingU32(blk + 4 + sub * 8);
  const uint32_t w1 = LoadStreamingU32(blk + 8 + sub * 8);
  const float4 x0 = *reinterpret_cast<const float4 *>(x_ptr);
  const float4 x1 = *reinterpret_cast<const float4 *>(x_ptr + 4);
  const float4 x2 = *reinterpret_cast<const float4 *>(x_ptr + 8);
  const float4 x3 = *reinterpret_cast<const float4 *>(x_ptr + 12);
  float acc = 0.0f;
  acc = fmaf(x0.x, Fp4Lut2x(w0), acc);
  acc = fmaf(x2.x, Fp4Lut2x(w0 >> 4U), acc);
  acc = fmaf(x0.y, Fp4Lut2x(w0 >> 8U), acc);
  acc = fmaf(x2.y, Fp4Lut2x(w0 >> 12U), acc);
  acc = fmaf(x0.z, Fp4Lut2x(w0 >> 16U), acc);
  acc = fmaf(x2.z, Fp4Lut2x(w0 >> 20U), acc);
  acc = fmaf(x0.w, Fp4Lut2x(w0 >> 24U), acc);
  acc = fmaf(x2.w, Fp4Lut2x(w0 >> 28U), acc);
  acc = fmaf(x1.x, Fp4Lut2x(w1), acc);
  acc = fmaf(x3.x, Fp4Lut2x(w1 >> 4U), acc);
  acc = fmaf(x1.y, Fp4Lut2x(w1 >> 8U), acc);
  acc = fmaf(x3.y, Fp4Lut2x(w1 >> 12U), acc);
  acc = fmaf(x1.z, Fp4Lut2x(w1 >> 16U), acc);
  acc = fmaf(x3.z, Fp4Lut2x(w1 >> 20U), acc);
  acc = fmaf(x1.w, Fp4Lut2x(w1 >> 24U), acc);
  acc = fmaf(x3.w, Fp4Lut2x(w1 >> 28U), acc);
  return acc * scale;
}

template <typename T>
__device__ __forceinline__ void LoadSubBlockInput16(const T *const src, float4 *const x0,
                                                    float4 *const x1, float4 *const x2,
                                                    float4 *const x3) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 v0 = *reinterpret_cast<const uint4 *>(src);
    const uint4 v1 = *reinterpret_cast<const uint4 *>(src + 8);
    const __nv_bfloat162 *const a = reinterpret_cast<const __nv_bfloat162 *>(&v0);
    const __nv_bfloat162 *const b = reinterpret_cast<const __nv_bfloat162 *>(&v1);
    const float2 f0 = __bfloat1622float2(a[0]);
    const float2 f1 = __bfloat1622float2(a[1]);
    const float2 f2 = __bfloat1622float2(a[2]);
    const float2 f3 = __bfloat1622float2(a[3]);
    const float2 f4 = __bfloat1622float2(b[0]);
    const float2 f5 = __bfloat1622float2(b[1]);
    const float2 f6 = __bfloat1622float2(b[2]);
    const float2 f7 = __bfloat1622float2(b[3]);
    *x0 = make_float4(f0.x, f0.y, f1.x, f1.y);
    *x1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    *x2 = make_float4(f4.x, f4.y, f5.x, f5.y);
    *x3 = make_float4(f6.x, f6.y, f7.x, f7.y);
  } else {
    *x0 = make_float4(ToFloat(src[0]), ToFloat(src[1]), ToFloat(src[2]), ToFloat(src[3]));
    *x1 = make_float4(ToFloat(src[4]), ToFloat(src[5]), ToFloat(src[6]), ToFloat(src[7]));
    *x2 = make_float4(ToFloat(src[8]), ToFloat(src[9]), ToFloat(src[10]), ToFloat(src[11]));
    *x3 = make_float4(ToFloat(src[12]), ToFloat(src[13]), ToFloat(src[14]), ToFloat(src[15]));
  }
}

__device__ __forceinline__ float DotNvfp4SubBlockRegs(const uint8_t *const blk, const int32_t sub,
                                                      const float4 x0, const float4 x1,
                                                      const float4 x2, const float4 x3) {
  const float scale = Fp8ScaleHalf(blk[sub]);
  const uint32_t w0 = LoadStreamingU32(blk + 4 + sub * 8);
  const uint32_t w1 = LoadStreamingU32(blk + 8 + sub * 8);
  float acc = 0.0f;
  acc = fmaf(x0.x, Fp4Lut2x(w0), acc);
  acc = fmaf(x2.x, Fp4Lut2x(w0 >> 4U), acc);
  acc = fmaf(x0.y, Fp4Lut2x(w0 >> 8U), acc);
  acc = fmaf(x2.y, Fp4Lut2x(w0 >> 12U), acc);
  acc = fmaf(x0.z, Fp4Lut2x(w0 >> 16U), acc);
  acc = fmaf(x2.z, Fp4Lut2x(w0 >> 20U), acc);
  acc = fmaf(x0.w, Fp4Lut2x(w0 >> 24U), acc);
  acc = fmaf(x2.w, Fp4Lut2x(w0 >> 28U), acc);
  acc = fmaf(x1.x, Fp4Lut2x(w1), acc);
  acc = fmaf(x3.x, Fp4Lut2x(w1 >> 4U), acc);
  acc = fmaf(x1.y, Fp4Lut2x(w1 >> 8U), acc);
  acc = fmaf(x3.y, Fp4Lut2x(w1 >> 12U), acc);
  acc = fmaf(x1.z, Fp4Lut2x(w1 >> 16U), acc);
  acc = fmaf(x3.z, Fp4Lut2x(w1 >> 20U), acc);
  acc = fmaf(x1.w, Fp4Lut2x(w1 >> 24U), acc);
  acc = fmaf(x3.w, Fp4Lut2x(w1 >> 28U), acc);
  return acc * scale;
}

__device__ __forceinline__ float DotNvfp4SmemSubBlockF32(const uint8_t *const blk,
                                                         const int32_t sub,
                                                         const float *const x_ptr) {
  const float scale = Fp8ScaleHalf(blk[sub]);
  const uint32_t *const w_ptr = reinterpret_cast<const uint32_t *>(blk + 4 + sub * 8);
  const uint32_t w0 = w_ptr[0];
  const uint32_t w1 = w_ptr[1];
  const float4 x0 = *reinterpret_cast<const float4 *>(x_ptr);
  const float4 x1 = *reinterpret_cast<const float4 *>(x_ptr + 4);
  const float4 x2 = *reinterpret_cast<const float4 *>(x_ptr + 8);
  const float4 x3 = *reinterpret_cast<const float4 *>(x_ptr + 12);
  float acc = 0.0f;
  acc = fmaf(x0.x, Fp4Lut2x(w0), acc);
  acc = fmaf(x2.x, Fp4Lut2x(w0 >> 4U), acc);
  acc = fmaf(x0.y, Fp4Lut2x(w0 >> 8U), acc);
  acc = fmaf(x2.y, Fp4Lut2x(w0 >> 12U), acc);
  acc = fmaf(x0.z, Fp4Lut2x(w0 >> 16U), acc);
  acc = fmaf(x2.z, Fp4Lut2x(w0 >> 20U), acc);
  acc = fmaf(x0.w, Fp4Lut2x(w0 >> 24U), acc);
  acc = fmaf(x2.w, Fp4Lut2x(w0 >> 28U), acc);
  acc = fmaf(x1.x, Fp4Lut2x(w1), acc);
  acc = fmaf(x3.x, Fp4Lut2x(w1 >> 4U), acc);
  acc = fmaf(x1.y, Fp4Lut2x(w1 >> 8U), acc);
  acc = fmaf(x3.y, Fp4Lut2x(w1 >> 12U), acc);
  acc = fmaf(x1.z, Fp4Lut2x(w1 >> 16U), acc);
  acc = fmaf(x3.z, Fp4Lut2x(w1 >> 20U), acc);
  acc = fmaf(x1.w, Fp4Lut2x(w1 >> 24U), acc);
  acc = fmaf(x3.w, Fp4Lut2x(w1 >> 28U), acc);
  return acc * scale;
}

__device__ __forceinline__ float DotNvfp4SmemSubBlockRegs(const uint8_t *const blk,
                                                          const int32_t sub, const float4 x0,
                                                          const float4 x1, const float4 x2,
                                                          const float4 x3) {
  const float scale = Fp8ScaleHalf(blk[sub]);
  const uint32_t *const w_ptr = reinterpret_cast<const uint32_t *>(blk + 4 + sub * 8);
  const uint32_t w0 = w_ptr[0];
  const uint32_t w1 = w_ptr[1];
  float acc = 0.0f;
  acc = fmaf(x0.x, Fp4Lut2x(w0), acc);
  acc = fmaf(x2.x, Fp4Lut2x(w0 >> 4U), acc);
  acc = fmaf(x0.y, Fp4Lut2x(w0 >> 8U), acc);
  acc = fmaf(x2.y, Fp4Lut2x(w0 >> 12U), acc);
  acc = fmaf(x0.z, Fp4Lut2x(w0 >> 16U), acc);
  acc = fmaf(x2.z, Fp4Lut2x(w0 >> 20U), acc);
  acc = fmaf(x0.w, Fp4Lut2x(w0 >> 24U), acc);
  acc = fmaf(x2.w, Fp4Lut2x(w0 >> 28U), acc);
  acc = fmaf(x1.x, Fp4Lut2x(w1), acc);
  acc = fmaf(x3.x, Fp4Lut2x(w1 >> 4U), acc);
  acc = fmaf(x1.y, Fp4Lut2x(w1 >> 8U), acc);
  acc = fmaf(x3.y, Fp4Lut2x(w1 >> 12U), acc);
  acc = fmaf(x1.z, Fp4Lut2x(w1 >> 16U), acc);
  acc = fmaf(x3.z, Fp4Lut2x(w1 >> 20U), acc);
  acc = fmaf(x1.w, Fp4Lut2x(w1 >> 24U), acc);
  acc = fmaf(x3.w, Fp4Lut2x(w1 >> 28U), acc);
  return acc * scale;
}

// Phase 1: Coalesced 128-bit streaming load + warp-staged NVFP4 Gate + Up + SwiGLU.
// Grid: (token_count * top_k, (intermediate_size + 7) / 8, 1), Block: (32, 8, 1).
template <typename T>
__global__ __launch_bounds__(256) void MoeNvfp4GateUpSwiGLUImpl(
    const T *const __restrict__ input, const int32_t *const __restrict__ expert_ids,
    const uint8_t *const __restrict__ gate_weight, const float *const __restrict__ gate_scales,
    const uint8_t *const __restrict__ up_weight, const float *const __restrict__ up_scales,
    const int32_t token_count, const int32_t top_k, const int32_t hidden_size,
    const int32_t intermediate_size, float *const __restrict__ intermediate) {
  const int32_t pair_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t warp_id = static_cast<int32_t>(threadIdx.y);
  const int32_t row =
      static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + warp_id;
  if (pair_idx >= token_count * top_k || row >= intermediate_size) {
    return;
  }
  const int32_t token = pair_idx / top_k;
  const int32_t expert = expert_ids[pair_idx];
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  const T *const token_in = input + static_cast<uint64_t>(token) * hidden_size;
  const int32_t blocks_per_row = hidden_size / 64;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 36ULL;
  const uint64_t expert_row_offset =
      (static_cast<uint64_t>(expert) * intermediate_size + static_cast<uint64_t>(row)) * row_bytes;
  const uint8_t *const g_row = gate_weight + expert_row_offset;
  const uint8_t *const u_row = up_weight + expert_row_offset;

  const int32_t blk_lane = lane >> 2;
  const int32_t sub = lane & 3;

  float gate_acc = 0.0f;
  float up_acc = 0.0f;

  // Fast path: stage full row (1152B = 72 x uint4) into per-warp shared memory via coalesced
  // 128-bit streaming loads, eliminating uncoalesced 36-byte strided global accesses.
  __shared__ uint4 smem_row[8][72];
  if (row_bytes == 1152ULL && (reinterpret_cast<uintptr_t>(g_row) & 15U) == 0U &&
      (reinterpret_cast<uintptr_t>(u_row) & 15U) == 0U) {
    uint4 *const warp_buf = smem_row[warp_id];
    const uint4 *const g_u4 = reinterpret_cast<const uint4 *>(g_row);
    const uint4 *const u_u4 = reinterpret_cast<const uint4 *>(u_row);
    const uint8_t *const warp_bytes = reinterpret_cast<const uint8_t *>(warp_buf);

    for (int32_t i = lane; i < 72; i += 32) {
      warp_buf[i] = LoadStreamingU128(g_u4 + i);
    }
    __syncwarp();
#pragma unroll
    for (int32_t it = 0; it < 4; ++it) {
      const int32_t b = blk_lane + it * 8;
      float4 x0;
      float4 x1;
      float4 x2;
      float4 x3;
      LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
      gate_acc += DotNvfp4SmemSubBlockRegs(warp_bytes + b * 36, sub, x0, x1, x2, x3);
    }
    __syncwarp();
    for (int32_t i = lane; i < 72; i += 32) {
      warp_buf[i] = LoadStreamingU128(u_u4 + i);
    }
    __syncwarp();
#pragma unroll
    for (int32_t it = 0; it < 4; ++it) {
      const int32_t b = blk_lane + it * 8;
      float4 x0;
      float4 x1;
      float4 x2;
      float4 x3;
      LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
      up_acc += DotNvfp4SmemSubBlockRegs(warp_bytes + b * 36, sub, x0, x1, x2, x3);
    }
  } else {
#pragma unroll 4
    for (int32_t b = blk_lane; b < blocks_per_row; b += 8) {
      float4 x0;
      float4 x1;
      float4 x2;
      float4 x3;
      LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
      gate_acc +=
          DotNvfp4SubBlockRegs(g_row + static_cast<uint64_t>(b) * 36ULL, sub, x0, x1, x2, x3);
      up_acc += DotNvfp4SubBlockRegs(u_row + static_cast<uint64_t>(b) * 36ULL, sub, x0, x1, x2, x3);
    }
  }

  gate_acc = WarpReduceSum32(gate_acc) * gate_scales[expert];
  up_acc = WarpReduceSum32(up_acc) * up_scales[expert];

  if (lane == 0) {
    const float silu_gate = __fdividef(gate_acc, 1.0f + __expf(-gate_acc));
    intermediate[static_cast<uint64_t>(pair_idx) * intermediate_size + row] = silu_gate * up_acc;
  }
}

// Compact GPU-side grouping table for M = 2..8 speculative verify (total_pairs <= 64).
// Fits inside 512 bytes (L2-resident) so GateUp and Down kernels read it with zero sync overhead.
struct MoeGroupMeta {
  int32_t unique_count;
  int32_t unique_experts[64];
  uint8_t group_offsets[65];
  uint8_t sorted_pairs[64];
};

// Single-block parallel kernel (Grid=(1,1,1), Block=(64,1,1)) that builds MoeGroupMeta once per
// MoE layer using two warps in shared memory (~2 us vs 57 us serial).
template <typename T>
__global__ void MoeBuildGroupMetaImpl(const int32_t *const __restrict__ expert_ids,
                                      const int32_t total_pairs,
                                      MoeGroupMeta *const __restrict__ meta) {
  __shared__ int32_t s_ids[64];
  __shared__ int32_t s_first[64];
  __shared__ uint8_t s_unique_idx[64];
  __shared__ uint8_t s_counts[64];
  __shared__ uint8_t s_offsets[65];
  __shared__ uint8_t s_local_rank[64];
  __shared__ int32_t s_unique_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t my_e = tid < total_pairs ? expert_ids[tid] : -1;
  s_ids[tid] = my_e;
  s_counts[tid] = 0U;
  __syncthreads();

  // Step 1 (64-way parallel): find first occurrence of my_e and local rank within its group.
  int32_t first_pos = tid;
  int32_t rank_in_group = 0;
  if (tid < total_pairs) {
    for (int32_t j = 0; j < tid; ++j) {
      if (s_ids[j] == my_e) {
        if (first_pos == tid) {
          first_pos = j;
        }
        ++rank_in_group;
      }
    }
  }
  s_first[tid] = first_pos;
  s_local_rank[tid] = static_cast<uint8_t>(rank_in_group);
  const bool is_first = (tid < total_pairs) && (first_pos == tid);

  // Step 2 (warp ballot): assign compact unique_idx to each first-occurrence position.
  const uint32_t mask0 = __ballot_sync(0xFFFFFFFFU, is_first);
  __shared__ int32_t s_warp0_unique;
  if (tid == 0) {
    s_warp0_unique = __popc(mask0);
  }
  __syncthreads();
  const int32_t lane = tid & 31;
  const uint32_t lower_mask = (1U << lane) - 1U;
  if (is_first) {
    const int32_t u_idx = (tid < 32 ? 0 : s_warp0_unique) + __popc(mask0 & lower_mask);
    s_unique_idx[tid] = static_cast<uint8_t>(u_idx);
    meta->unique_experts[u_idx] = my_e;
  }
  if (tid == 32) {
    const int32_t total_unique = s_warp0_unique + __popc(mask0);
    s_unique_count = total_unique;
    meta->unique_count = total_unique;
  }
  __syncthreads();

  // Step 3 (64-way parallel): count occurrences per unique expert (last occurrence has max rank).
  if (tid < total_pairs) {
    const int32_t u_idx = static_cast<int32_t>(s_unique_idx[first_pos]);
    bool is_last = true;
    for (int32_t j = tid + 1; j < total_pairs; ++j) {
      if (s_ids[j] == my_e) {
        is_last = false;
        break;
      }
    }
    if (is_last) {
      s_counts[u_idx] = static_cast<uint8_t>(rank_in_group + 1);
    }
  }
  __syncthreads();

  // Step 4 (parallel prefix sum over unique_count <= 64): compute group_offsets.
  // Note: blockDim.x is 64 (tid in 0..63), so tid == 64 never runs when unique_count == 64;
  // write the sentinel group_offsets[unique_count] = total_pairs explicitly from tid == 0.
  const int32_t unique_count = s_unique_count;
  if (tid < unique_count) {
    int32_t off = 0;
    for (int32_t u = 0; u < tid; ++u) {
      off += static_cast<int32_t>(s_counts[u]);
    }
    s_offsets[tid] = static_cast<uint8_t>(off);
    meta->group_offsets[tid] = static_cast<uint8_t>(off);
  }
  if (tid == 0) {
    s_offsets[unique_count] = static_cast<uint8_t>(total_pairs);
    meta->group_offsets[unique_count] = static_cast<uint8_t>(total_pairs);
  }
  __syncthreads();

  // Step 5 (64-way parallel): scatter pair indices into sorted_pairs.
  if (tid < total_pairs) {
    const int32_t u_idx = static_cast<int32_t>(s_unique_idx[first_pos]);
    const int32_t dst = static_cast<int32_t>(s_offsets[u_idx]) + static_cast<int32_t>(rank_in_group);
    meta->sorted_pairs[dst] = static_cast<uint8_t>(tid);
  }
}

// Phase 1 (Grouped for M = 2..8, token_count * top_k <= 64):
// Reads pre-built L2-resident MoeGroupMeta with zero per-block deduplication or __syncthreads().
// Streams each unique expert's NVFP4 gate/up rows once into per-warp shared memory and reuses
// them across all tokens routed to that expert.
// Grid: (token_count * top_k, (intermediate_size + 7) / 8, 1), Block: (32, 8, 1).
template <typename T>
__global__ __launch_bounds__(256) void MoeNvfp4GroupedGateUpSwiGLUImpl(
    const T *const __restrict__ input, const MoeGroupMeta *const __restrict__ meta,
    const uint8_t *const __restrict__ gate_weight, const float *const __restrict__ gate_scales,
    const uint8_t *const __restrict__ up_weight, const float *const __restrict__ up_scales,
    const int32_t top_k, const int32_t hidden_size, const int32_t intermediate_size,
    float *const __restrict__ intermediate) {
  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  if (group_idx >= meta->unique_count) {
    return;
  }
  const int32_t warp_id = static_cast<int32_t>(threadIdx.y);
  const int32_t row =
      static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + warp_id;
  if (row >= intermediate_size) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t expert = meta->unique_experts[group_idx];
  const int32_t begin = static_cast<int32_t>(meta->group_offsets[group_idx]);
  const int32_t end = static_cast<int32_t>(meta->group_offsets[group_idx + 1]);
  const int32_t match_count = end - begin;

  const int32_t blocks_per_row = hidden_size / 64;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 36ULL;
  const uint64_t expert_row_offset =
      (static_cast<uint64_t>(expert) * intermediate_size + static_cast<uint64_t>(row)) * row_bytes;
  const uint8_t *const g_row = gate_weight + expert_row_offset;
  const uint8_t *const u_row = up_weight + expert_row_offset;

  const int32_t blk_lane = lane >> 2;
  const int32_t sub = lane & 3;
  const float g_scale = gate_scales[expert];
  const float u_scale = up_scales[expert];

  __shared__ uint4 smem_row[8][72];
  __shared__ float s_gate_vals[8][8];
  const bool use_fast_stage = row_bytes == 1152ULL &&
                              (reinterpret_cast<uintptr_t>(g_row) & 15U) == 0U &&
                              (reinterpret_cast<uintptr_t>(u_row) & 15U) == 0U;

  if (use_fast_stage && match_count <= 8) {
    uint4 *const warp_buf = smem_row[warp_id];
    const uint4 *const g_u4 = reinterpret_cast<const uint4 *>(g_row);
    const uint4 *const u_u4 = reinterpret_cast<const uint4 *>(u_row);
    const uint8_t *const warp_bytes = reinterpret_cast<const uint8_t *>(warp_buf);

    for (int32_t i = lane; i < 72; i += 32) {
      warp_buf[i] = LoadStreamingU128(g_u4 + i);
    }
    __syncwarp();
    for (int32_t m = 0; m < match_count; ++m) {
      const int32_t token = static_cast<int32_t>(meta->sorted_pairs[begin + m]) / top_k;
      const T *const token_in = input + static_cast<uint64_t>(token) * hidden_size;
      float acc = 0.0f;
#pragma unroll
      for (int32_t it = 0; it < 4; ++it) {
        const int32_t b = blk_lane + it * 8;
        float4 x0;
        float4 x1;
        float4 x2;
        float4 x3;
        LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
        acc += DotNvfp4SmemSubBlockRegs(warp_bytes + b * 36, sub, x0, x1, x2, x3);
      }
      acc = WarpReduceSum32(acc) * g_scale;
      if (lane == 0) {
        s_gate_vals[warp_id][m] = acc;
      }
    }
    __syncwarp();

    for (int32_t i = lane; i < 72; i += 32) {
      warp_buf[i] = LoadStreamingU128(u_u4 + i);
    }
    __syncwarp();
    for (int32_t m = 0; m < match_count; ++m) {
      const int32_t pair_idx = static_cast<int32_t>(meta->sorted_pairs[begin + m]);
      const int32_t token = pair_idx / top_k;
      const T *const token_in = input + static_cast<uint64_t>(token) * hidden_size;
      float acc = 0.0f;
#pragma unroll
      for (int32_t it = 0; it < 4; ++it) {
        const int32_t b = blk_lane + it * 8;
        float4 x0;
        float4 x1;
        float4 x2;
        float4 x3;
        LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
        acc += DotNvfp4SmemSubBlockRegs(warp_bytes + b * 36, sub, x0, x1, x2, x3);
      }
      acc = WarpReduceSum32(acc) * u_scale;
      if (lane == 0) {
        const float g = s_gate_vals[warp_id][m];
        const float silu_gate = __fdividef(g, 1.0f + __expf(-g));
        intermediate[static_cast<uint64_t>(pair_idx) * intermediate_size + row] = silu_gate * acc;
      }
    }
    return;
  }

  for (int32_t m = 0; m < match_count; ++m) {
    const int32_t pair_idx = static_cast<int32_t>(meta->sorted_pairs[begin + m]);
    const int32_t token = pair_idx / top_k;
    const T *const token_in = input + static_cast<uint64_t>(token) * hidden_size;
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (int32_t b = blk_lane; b < blocks_per_row; b += 8) {
      float4 x0;
      float4 x1;
      float4 x2;
      float4 x3;
      LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
      gate_acc +=
          DotNvfp4SubBlockRegs(g_row + static_cast<uint64_t>(b) * 36ULL, sub, x0, x1, x2, x3);
      up_acc += DotNvfp4SubBlockRegs(u_row + static_cast<uint64_t>(b) * 36ULL, sub, x0, x1, x2, x3);
    }
    gate_acc = WarpReduceSum32(gate_acc) * g_scale;
    up_acc = WarpReduceSum32(up_acc) * u_scale;
    if (lane == 0) {
      const float silu_gate = __fdividef(gate_acc, 1.0f + __expf(-gate_acc));
      intermediate[static_cast<uint64_t>(pair_idx) * intermediate_size + row] = silu_gate * up_acc;
    }
  }
}

// Prefill expert-grouping metadata for M > 8 (expert_count <= 512, total_pairs <= 8192).
struct MoePrefillMeta {
  int32_t expert_counts[512];
  int32_t expert_offsets[513];
  int32_t pair_local_rank[8192];
  int32_t sorted_pairs[8192];
};

template <typename T>
__global__ void MoePrefillPrepareImpl(MoePrefillMeta *const __restrict__ meta,
                                      const int32_t expert_count,
                                      float *const __restrict__ output_accum,
                                      const uint64_t output_elements) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < static_cast<uint64_t>(expert_count)) {
    meta->expert_counts[idx] = 0;
  }
  if (idx < output_elements) {
    output_accum[idx] = 0.0f;
  }
}

template <typename T>
__global__ void MoePrefillCountAndRankImpl(const int32_t *const __restrict__ expert_ids,
                                           const int32_t total_pairs,
                                           MoePrefillMeta *const __restrict__ meta) {
  const int32_t p = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (p >= total_pairs) {
    return;
  }
  const int32_t expert = expert_ids[p];
  meta->pair_local_rank[p] = atomicAdd(&meta->expert_counts[expert], 1);
}

template <typename T>
__global__ void MoePrefillPrefixSumImpl(MoePrefillMeta *const __restrict__ meta,
                                        const int32_t expert_count) {
  if (threadIdx.x != 0) {
    return;
  }
  int32_t sum = 0;
  for (int32_t e = 0; e < expert_count; ++e) {
    meta->expert_offsets[e] = sum;
    sum += meta->expert_counts[e];
  }
  meta->expert_offsets[expert_count] = sum;
}

template <typename T>
__global__ void MoePrefillScatterImpl(const int32_t *const __restrict__ expert_ids,
                                      const int32_t total_pairs,
                                      MoePrefillMeta *const __restrict__ meta) {
  const int32_t p = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (p >= total_pairs) {
    return;
  }
  const int32_t expert = expert_ids[p];
  const int32_t dst = meta->expert_offsets[expert] + meta->pair_local_rank[p];
  meta->sorted_pairs[dst] = p;
}

// Prefill Phase 1: Streams each expert's NVFP4 gate and up rows once per chunk and reuses them
// across all tokens routed to that expert (cuts weight traffic by ~16x at M=512).
// Grid: ((intermediate_size + 7) / 8, expert_count, 1) so all SMs share the active expert's
// input activations in L2 before moving to the next expert. Block: (32, 8, 1).
template <typename T>
__global__ __launch_bounds__(256) void MoeNvfp4PrefillGateUpSwiGLUImpl(
    const T *const __restrict__ input, const MoePrefillMeta *const __restrict__ meta,
    const uint8_t *const __restrict__ gate_weight, const float *const __restrict__ gate_scales,
    const uint8_t *const __restrict__ up_weight, const float *const __restrict__ up_scales,
    const int32_t top_k, const int32_t hidden_size, const int32_t intermediate_size,
    float *const __restrict__ intermediate) {
  const int32_t expert = static_cast<int32_t>(blockIdx.y);
  const int32_t begin = meta->expert_offsets[expert];
  const int32_t end = meta->expert_offsets[expert + 1];
  const int32_t warp_id = static_cast<int32_t>(threadIdx.y);
  const int32_t row =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.y) + warp_id;
  if (begin >= end || row >= intermediate_size) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t blocks_per_row = hidden_size / 64;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 36ULL;
  const uint64_t expert_row_offset =
      (static_cast<uint64_t>(expert) * intermediate_size + static_cast<uint64_t>(row)) * row_bytes;
  const uint8_t *const g_row = gate_weight + expert_row_offset;
  const uint8_t *const u_row = up_weight + expert_row_offset;
  const int32_t blk_lane = lane >> 2;
  const int32_t sub = lane & 3;
  const float g_scale = gate_scales[expert];
  const float u_scale = up_scales[expert];

  __shared__ uint4 smem_row[8][72];
  const bool use_fast_stage = row_bytes == 1152ULL &&
                              (reinterpret_cast<uintptr_t>(g_row) & 15U) == 0U &&
                              (reinterpret_cast<uintptr_t>(u_row) & 15U) == 0U;
  if (use_fast_stage) {
    uint4 *const warp_buf = smem_row[warp_id];
    const uint4 *const g_u4 = reinterpret_cast<const uint4 *>(g_row);
    const uint4 *const u_u4 = reinterpret_cast<const uint4 *>(u_row);
    const uint8_t *const warp_bytes = reinterpret_cast<const uint8_t *>(warp_buf);

    for (int32_t i = lane; i < 72; i += 32) {
      warp_buf[i] = LoadStreamingU128(g_u4 + i);
    }
    __syncwarp();
    for (int32_t idx = begin; idx < end; ++idx) {
      const int32_t pair_idx = meta->sorted_pairs[idx];
      const int32_t token = pair_idx / top_k;
      const T *const token_in = input + static_cast<uint64_t>(token) * hidden_size;
      float acc = 0.0f;
#pragma unroll
      for (int32_t it = 0; it < 4; ++it) {
        const int32_t b = blk_lane + it * 8;
        float4 x0;
        float4 x1;
        float4 x2;
        float4 x3;
        LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
        acc += DotNvfp4SmemSubBlockRegs(warp_bytes + b * 36, sub, x0, x1, x2, x3);
      }
      const float g = WarpReduceSum32(acc) * g_scale;
      if (lane == 0) {
        intermediate[static_cast<uint64_t>(pair_idx) * intermediate_size + row] =
            __fdividef(g, 1.0f + __expf(-g));
      }
    }
    __syncwarp();
    for (int32_t i = lane; i < 72; i += 32) {
      warp_buf[i] = LoadStreamingU128(u_u4 + i);
    }
    __syncwarp();
    for (int32_t idx = begin; idx < end; ++idx) {
      const int32_t pair_idx = meta->sorted_pairs[idx];
      const int32_t token = pair_idx / top_k;
      const T *const token_in = input + static_cast<uint64_t>(token) * hidden_size;
      float acc = 0.0f;
#pragma unroll
      for (int32_t it = 0; it < 4; ++it) {
        const int32_t b = blk_lane + it * 8;
        float4 x0;
        float4 x1;
        float4 x2;
        float4 x3;
        LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
        acc += DotNvfp4SmemSubBlockRegs(warp_bytes + b * 36, sub, x0, x1, x2, x3);
      }
      const float u = WarpReduceSum32(acc) * u_scale;
      if (lane == 0) {
        const uint64_t out_off = static_cast<uint64_t>(pair_idx) * intermediate_size + row;
        intermediate[out_off] *= u;
      }
    }
    return;
  }

  for (int32_t idx = begin; idx < end; ++idx) {
    const int32_t pair_idx = meta->sorted_pairs[idx];
    const int32_t token = pair_idx / top_k;
    const T *const token_in = input + static_cast<uint64_t>(token) * hidden_size;
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (int32_t b = blk_lane; b < blocks_per_row; b += 8) {
      float4 x0;
      float4 x1;
      float4 x2;
      float4 x3;
      LoadSubBlockInput16(token_in + b * 64 + sub * 16, &x0, &x1, &x2, &x3);
      gate_acc +=
          DotNvfp4SubBlockRegs(g_row + static_cast<uint64_t>(b) * 36ULL, sub, x0, x1, x2, x3);
      up_acc += DotNvfp4SubBlockRegs(u_row + static_cast<uint64_t>(b) * 36ULL, sub, x0, x1, x2, x3);
    }
    const float g = WarpReduceSum32(gate_acc) * g_scale;
    const float u = WarpReduceSum32(up_acc) * u_scale;
    if (lane == 0) {
      intermediate[static_cast<uint64_t>(pair_idx) * intermediate_size + row] =
          __fdividef(g, 1.0f + __expf(-g)) * u;
    }
  }
}

// Prefill Phase 2: Streams each expert's NVFP4 down row once per chunk and accumulates into FP32.
// Grid: ((hidden_size + 7) / 8, expert_count, 1) so concurrent SMs update disjoint out_row
// slices for the same expert, eliminating cross-expert atomicAdd contention. Block: (32, 8, 1).
template <typename T>
__global__ __launch_bounds__(256) void MoeNvfp4PrefillDownImpl(
    const float *const __restrict__ intermediate, const MoePrefillMeta *const __restrict__ meta,
    const float *const __restrict__ expert_weights, const uint8_t *const __restrict__ down_weight,
    const float *const __restrict__ down_scales, const int32_t top_k, const int32_t hidden_size,
    const int32_t intermediate_size, float *const __restrict__ output_accum) {
  const int32_t expert = static_cast<int32_t>(blockIdx.y);
  const int32_t begin = meta->expert_offsets[expert];
  const int32_t end = meta->expert_offsets[expert + 1];
  const int32_t warp_id = static_cast<int32_t>(threadIdx.y);
  const int32_t out_row =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.y) + warp_id;
  if (begin >= end || out_row >= hidden_size) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t blocks_per_row = intermediate_size / 64;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 36ULL;
  const uint64_t expert_row_offset =
      (static_cast<uint64_t>(expert) * hidden_size + static_cast<uint64_t>(out_row)) * row_bytes;
  const uint8_t *const d_row = down_weight + expert_row_offset;
  const int32_t blk_lane = lane >> 2;
  const int32_t sub = lane & 3;
  const float d_scale = down_scales[expert];

  __shared__ uint4 smem_down[8][18];
  const bool use_fast_stage =
      row_bytes == 288ULL && (reinterpret_cast<uintptr_t>(d_row) & 15U) == 0U;
  if (use_fast_stage) {
    if (lane < 18) {
      smem_down[warp_id][lane] = LoadStreamingU128(reinterpret_cast<const uint4 *>(d_row) + lane);
    }
    __syncwarp();
    const uint8_t *const warp_bytes = reinterpret_cast<const uint8_t *>(smem_down[warp_id]);
    const uint8_t *const blk = warp_bytes + blk_lane * 36;
    const float sc = Fp8ScaleHalf(blk[sub]);
    const uint32_t *const wp = reinterpret_cast<const uint32_t *>(blk + 4 + sub * 8);
    const uint32_t w0 = wp[0];
    const uint32_t w1 = wp[1];
    const float4 fw0 = make_float4(Fp4Lut2x(w0) * sc, Fp4Lut2x(w0 >> 8U) * sc,
                                   Fp4Lut2x(w0 >> 16U) * sc, Fp4Lut2x(w0 >> 24U) * sc);
    const float4 fw1 = make_float4(Fp4Lut2x(w1) * sc, Fp4Lut2x(w1 >> 8U) * sc,
                                   Fp4Lut2x(w1 >> 16U) * sc, Fp4Lut2x(w1 >> 24U) * sc);
    const float4 fw2 = make_float4(Fp4Lut2x(w0 >> 4U) * sc, Fp4Lut2x(w0 >> 12U) * sc,
                                   Fp4Lut2x(w0 >> 20U) * sc, Fp4Lut2x(w0 >> 28U) * sc);
    const float4 fw3 = make_float4(Fp4Lut2x(w1 >> 4U) * sc, Fp4Lut2x(w1 >> 12U) * sc,
                                   Fp4Lut2x(w1 >> 20U) * sc, Fp4Lut2x(w1 >> 28U) * sc);
    const int32_t x_off = blk_lane * 64 + sub * 16;
    for (int32_t idx = begin; idx < end; ++idx) {
      const int32_t pair_idx = meta->sorted_pairs[idx];
      const int32_t token = pair_idx / top_k;
      const float router_w = expert_weights[pair_idx] * d_scale;
      const float *const x_ptr =
          intermediate + static_cast<uint64_t>(pair_idx) * intermediate_size + x_off;
      const float4 x0 = *reinterpret_cast<const float4 *>(x_ptr);
      const float4 x1 = *reinterpret_cast<const float4 *>(x_ptr + 4);
      const float4 x2 = *reinterpret_cast<const float4 *>(x_ptr + 8);
      const float4 x3 = *reinterpret_cast<const float4 *>(x_ptr + 12);
      float s = fmaf(x0.x, fw0.x, 0.0f);
      s = fmaf(x0.y, fw0.y, s);
      s = fmaf(x0.z, fw0.z, s);
      s = fmaf(x0.w, fw0.w, s);
      s = fmaf(x1.x, fw1.x, s);
      s = fmaf(x1.y, fw1.y, s);
      s = fmaf(x1.z, fw1.z, s);
      s = fmaf(x1.w, fw1.w, s);
      s = fmaf(x2.x, fw2.x, s);
      s = fmaf(x2.y, fw2.y, s);
      s = fmaf(x2.z, fw2.z, s);
      s = fmaf(x2.w, fw2.w, s);
      s = fmaf(x3.x, fw3.x, s);
      s = fmaf(x3.y, fw3.y, s);
      s = fmaf(x3.z, fw3.z, s);
      s = fmaf(x3.w, fw3.w, s);
      const float acc = WarpReduceSum32(s);
      if (lane == 0) {
        atomicAdd(&output_accum[static_cast<uint64_t>(token) * hidden_size + out_row],
                  router_w * acc);
      }
    }
    return;
  }

  for (int32_t idx = begin; idx < end; ++idx) {
    const int32_t pair_idx = meta->sorted_pairs[idx];
    const int32_t token = pair_idx / top_k;
    const float router_w = expert_weights[pair_idx] * d_scale;
    const float *const x_base = intermediate + static_cast<uint64_t>(pair_idx) * intermediate_size;
    float acc = 0.0f;
    for (int32_t b = blk_lane; b < blocks_per_row; b += 8) {
      acc += DotNvfp4SubBlockF32(d_row + static_cast<uint64_t>(b) * 36ULL, sub,
                                 x_base + b * 64 + sub * 16);
    }
    acc = WarpReduceSum32(acc);
    if (lane == 0) {
      atomicAdd(&output_accum[static_cast<uint64_t>(token) * hidden_size + out_row],
                router_w * acc);
    }
  }
}

template <typename T>
__global__ void MoePrefillFinalizeOutputImpl(const float *const __restrict__ output_accum,
                                             const uint64_t output_elements,
                                             T *const __restrict__ output) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < output_elements) {
    output[idx] = FromFloat<T>(output_accum[idx]);
  }
}

// Phase 2: Coalesced 128-bit streaming load + warp-staged NVFP4 Down projection + weighted accum.
// Grid: (token_count, (hidden_size + 7) / 8, 1), Block: (32, 8, 1).
template <typename T>
__global__ __launch_bounds__(256) void MoeNvfp4DownAccumImpl(
    const float *const __restrict__ intermediate, const int32_t *const __restrict__ expert_ids,
    const float *const __restrict__ expert_weights, const uint8_t *const __restrict__ down_weight,
    const float *const __restrict__ down_scales, const int32_t token_count, const int32_t top_k,
    const int32_t hidden_size, const int32_t intermediate_size, T *const __restrict__ output) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t warp_id = static_cast<int32_t>(threadIdx.y);
  const int32_t out_row =
      static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + warp_id;
  if (token >= token_count || out_row >= hidden_size) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t blocks_per_row = intermediate_size / 64;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 36ULL;
  const int32_t blk_lane = lane >> 2;
  const int32_t sub = lane & 3;

  __shared__ uint4 smem_down[2][8][18];
  const bool use_fast_stage =
      row_bytes == 288ULL && (reinterpret_cast<uintptr_t>(down_weight) & 15U) == 0U;

  float total_acc = 0.0f;
  const uint64_t meta_base = static_cast<uint64_t>(token) * top_k;
  const float *const token_inter =
      intermediate + static_cast<uint64_t>(token) * top_k * intermediate_size;
  if (use_fast_stage && top_k > 0) {
    int32_t cur_expert = expert_ids[meta_base];
    const uint8_t *cur_row =
        down_weight +
        (static_cast<uint64_t>(cur_expert) * hidden_size + static_cast<uint64_t>(out_row)) * 288ULL;
    if (lane < 18) {
      smem_down[0][warp_id][lane] = LoadStreamingU128(reinterpret_cast<const uint4 *>(cur_row) + lane);
    }
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t buf_idx = k & 1;
      const int32_t next_buf = buf_idx ^ 1;
      int32_t next_expert = 0;
      if (k + 1 < top_k) {
        next_expert = expert_ids[meta_base + k + 1];
        const uint8_t *const next_row =
            down_weight +
            (static_cast<uint64_t>(next_expert) * hidden_size + static_cast<uint64_t>(out_row)) *
                288ULL;
        if (lane < 18) {
          smem_down[next_buf][warp_id][lane] =
              LoadStreamingU128(reinterpret_cast<const uint4 *>(next_row) + lane);
        }
      }
      __syncwarp();
      const float router_w = expert_weights[meta_base + k] * down_scales[cur_expert];
      const uint8_t *const warp_bytes = reinterpret_cast<const uint8_t *>(smem_down[buf_idx][warp_id]);
      const float *const x_base = token_inter + static_cast<uint64_t>(k) * intermediate_size;
      const float acc = DotNvfp4SmemSubBlockF32(warp_bytes + blk_lane * 36, sub,
                                                x_base + blk_lane * 64 + sub * 16);
      total_acc = fmaf(router_w, acc, total_acc);
      cur_expert = next_expert;
    }
  } else {
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t expert = expert_ids[meta_base + k];
      const float router_w = expert_weights[meta_base + k] * down_scales[expert];
      const uint64_t expert_row_offset =
          (static_cast<uint64_t>(expert) * hidden_size + static_cast<uint64_t>(out_row)) * row_bytes;
      const uint8_t *const d_row = down_weight + expert_row_offset;
      const float *const x_base = token_inter + static_cast<uint64_t>(k) * intermediate_size;

      float acc = 0.0f;
      for (int32_t b = blk_lane; b < blocks_per_row; b += 8) {
        acc += DotNvfp4SubBlockF32(d_row + static_cast<uint64_t>(b) * 36ULL, sub,
                                   x_base + b * 64 + sub * 16);
      }
      total_acc = fmaf(router_w, acc, total_acc);
    }
  }

  total_acc = WarpReduceSum32(total_acc);
  if (lane == 0) {
    output[static_cast<uint64_t>(token) * hidden_size + out_row] = FromFloat<T>(total_acc);
  }
}

template <typename T>
__global__ void SharedExpertGateAddImpl(const T *const __restrict__ routed_output,
                                        const T *const __restrict__ shared_output,
                                        const T *const __restrict__ gate_logit,
                                        const int32_t token_count, const int32_t hidden_size,
                                        T *const __restrict__ output) {
  const uint64_t total = static_cast<uint64_t>(token_count) * hidden_size;
  const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const int32_t token = static_cast<int32_t>(index / static_cast<uint64_t>(hidden_size));
  const float gate = 1.0f / (1.0f + __expf(-ToFloat(gate_logit[token])));
  output[index] =
      FromFloat<T>(fmaf(gate, ToFloat(shared_output[index]), ToFloat(routed_output[index])));
}

} // namespace moe_kernel
} // namespace kernels
} // namespace omni_runtime

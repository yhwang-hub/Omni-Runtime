#pragma once

#include <cstdint>
#include <type_traits>

#include <kernels/common/cuda/cuda_primitives.cuh>
#include <kernels/common/cuda/kernel_type_utils.h>
#include <kernels/ops/linear/matmul_kernel/tensor_core.cuh>

namespace omni_runtime {
namespace kernels {
namespace moe_fp8_kernel {

using cuda_primitives::LoadStreamingU128;
using cuda_primitives::WarpReduceSumFull;

__device__ __forceinline__ void Fp8Mma(const uint32_t (&a)[4], const uint32_t (&b)[2],
                                       float *const c) {
#if __CUDA_ARCH__ >= 890
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  asm volatile("trap;");
#endif
}

template <int32_t kIsAligned>
__device__ __forceinline__ void Copy16Async(uint8_t *const dst, const uint8_t *const src,
                                            const bool is_valid) {
  if constexpr (kIsAligned != 0) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(smem_addr), "l"(src), "r"(is_valid ? 16 : 0));
  } else {
    uint4 zero = {0U, 0U, 0U, 0U};
    if (is_valid) {
      uint8_t *const bytes = reinterpret_cast<uint8_t *>(&zero);
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        bytes[i] = src[i];
      }
    }
    *reinterpret_cast<uint4 *>(dst) = zero;
  }
}

__device__ __forceinline__ void Load16Fp8AsFloat(const uint8_t *const ptr, const bool is_aligned,
                                                 float *const out) {
  uint32_t words[4];
  if (is_aligned) {
    const uint4 packed = LoadStreamingU128(ptr);
    words[0] = packed.x;
    words[1] = packed.y;
    words[2] = packed.z;
    words[3] = packed.w;
  } else {
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      words[i] = static_cast<uint32_t>(ptr[i * 4]) |
                 (static_cast<uint32_t>(ptr[i * 4 + 1]) << 8U) |
                 (static_cast<uint32_t>(ptr[i * 4 + 2]) << 16U) |
                 (static_cast<uint32_t>(ptr[i * 4 + 3]) << 24U);
    }
  }
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    DecodeFp8E4M3x4(words[i], out + i * 4);
  }
}

template <typename T>
__device__ __forceinline__ float Dot16Scalar(const T *const x_ptr, const float *const w_vals) {
  float acc = 0.0F;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if ((reinterpret_cast<uintptr_t>(x_ptr) & 15U) == 0U) {
      const uint4 v0 = *reinterpret_cast<const uint4 *>(x_ptr);
      const uint4 v1 = *reinterpret_cast<const uint4 *>(x_ptr + 8);
      const __nv_bfloat162 *const a = reinterpret_cast<const __nv_bfloat162 *>(&v0);
      const __nv_bfloat162 *const b = reinterpret_cast<const __nv_bfloat162 *>(&v1);
      // Match M=1 MoeFp8GateUpSwiGLUImpl linear FMA order (0..7 then 8..15) bit-for-bit.
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(a[i]);
        acc = fmaf(f0.x, w_vals[i * 2], acc);
        acc = fmaf(f0.y, w_vals[i * 2 + 1], acc);
      }
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 f1 = __bfloat1622float2(b[i]);
        acc = fmaf(f1.x, w_vals[8 + i * 2], acc);
        acc = fmaf(f1.y, w_vals[8 + i * 2 + 1], acc);
      }
      return acc;
    }
  } else if constexpr (std::is_same_v<T, __half>) {
    if ((reinterpret_cast<uintptr_t>(x_ptr) & 15U) == 0U) {
      const uint4 v0 = *reinterpret_cast<const uint4 *>(x_ptr);
      const uint4 v1 = *reinterpret_cast<const uint4 *>(x_ptr + 8);
      const __half2 *const a = reinterpret_cast<const __half2 *>(&v0);
      const __half2 *const b = reinterpret_cast<const __half2 *>(&v1);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 f0 = __half22float2(a[i]);
        acc = fmaf(f0.x, w_vals[i * 2], acc);
        acc = fmaf(f0.y, w_vals[i * 2 + 1], acc);
      }
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 f1 = __half22float2(b[i]);
        acc = fmaf(f1.x, w_vals[8 + i * 2], acc);
        acc = fmaf(f1.y, w_vals[8 + i * 2 + 1], acc);
      }
      return acc;
    }
  } else if constexpr (std::is_same_v<T, float>) {
    if ((reinterpret_cast<uintptr_t>(x_ptr) & 15U) == 0U) {
      const float4 x0 = *reinterpret_cast<const float4 *>(x_ptr);
      const float4 x1 = *reinterpret_cast<const float4 *>(x_ptr + 4);
      const float4 x2 = *reinterpret_cast<const float4 *>(x_ptr + 8);
      const float4 x3 = *reinterpret_cast<const float4 *>(x_ptr + 12);
      acc = fmaf(x0.x, w_vals[0], acc);
      acc = fmaf(x0.y, w_vals[1], acc);
      acc = fmaf(x0.z, w_vals[2], acc);
      acc = fmaf(x0.w, w_vals[3], acc);
      acc = fmaf(x1.x, w_vals[4], acc);
      acc = fmaf(x1.y, w_vals[5], acc);
      acc = fmaf(x1.z, w_vals[6], acc);
      acc = fmaf(x1.w, w_vals[7], acc);
      acc = fmaf(x2.x, w_vals[8], acc);
      acc = fmaf(x2.y, w_vals[9], acc);
      acc = fmaf(x2.z, w_vals[10], acc);
      acc = fmaf(x2.w, w_vals[11], acc);
      acc = fmaf(x3.x, w_vals[12], acc);
      acc = fmaf(x3.y, w_vals[13], acc);
      acc = fmaf(x3.z, w_vals[14], acc);
      acc = fmaf(x3.w, w_vals[15], acc);
      return acc;
    }
  }
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    acc = fmaf(ToFloat(x_ptr[i]), w_vals[i], acc);
  }
  return acc;
}

// ---------------------------------------------------------------------------
// M = 1 Decode Phase 1: Fused FP8 Gate + Up + SwiGLU with shared-memory input cache
// and K-block register prefetch pipelining.
// Grid: (token_count * top_k, (intermediate_size + 7) / 8, 1), Block: (32, 8, 1).
// ---------------------------------------------------------------------------
template <typename T>
__global__ __launch_bounds__(256) void MoeFp8GateUpSwiGLUImpl(
    const T *const __restrict__ input, const int32_t *const __restrict__ expert_ids,
    const uint8_t *const __restrict__ gate_weight, const float *const __restrict__ gate_scales,
    const uint8_t *const __restrict__ up_weight, const float *const __restrict__ up_scales,
    const int32_t token_count, const int32_t top_k, const int32_t hidden_size,
    const int32_t intermediate_size, float *const __restrict__ intermediate) {
  const int32_t pair_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t warp_id = static_cast<int32_t>(threadIdx.y);
  const int32_t row =
      static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + warp_id;
  if (pair_idx >= token_count * top_k) {
    return;
  }
  const int32_t token = pair_idx / top_k;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t tid = warp_id * 32 + lane;
  const T *const token_in = input + static_cast<uint64_t>(token) * hidden_size;

  __shared__ float s_input[2048];
  const bool use_smem_input = hidden_size <= 2048;
  if (use_smem_input) {
    for (int32_t idx = tid; idx < hidden_size; idx += 256) {
      s_input[idx] = ToFloat(token_in[idx]);
    }
    __syncthreads();
  }
  if (row >= intermediate_size) {
    return;
  }

  const int32_t expert = expert_ids[pair_idx];
  const int32_t k_blocks = hidden_size >> 7;
  const int32_t n_blocks = intermediate_size >> 7;
  const uint64_t row_off =
      (static_cast<uint64_t>(expert) * intermediate_size + static_cast<uint64_t>(row)) *
      static_cast<uint64_t>(hidden_size);
  const uint8_t *const g_row = gate_weight + row_off;
  const uint8_t *const u_row = up_weight + row_off;
  const bool g_aligned = (reinterpret_cast<uintptr_t>(g_row) & 15U) == 0U;
  const bool u_aligned = (reinterpret_cast<uintptr_t>(u_row) & 15U) == 0U;
  const uint64_t scale_row_base =
      (static_cast<uint64_t>(expert) * n_blocks + static_cast<uint64_t>(row >> 7)) *
      static_cast<uint64_t>(k_blocks);

  const int32_t warp_blk = lane >> 3;
  const int32_t lane_in_blk = lane & 7;
  float gate_acc = 0.0F;
  float up_acc = 0.0F;

  if (use_smem_input && g_aligned && u_aligned && warp_blk < k_blocks) {
    int32_t cur_first = (warp_blk << 7) + (lane_in_blk << 4);
    uint4 cur_g = LoadStreamingU128(g_row + cur_first);
    uint4 cur_u = LoadStreamingU128(u_row + cur_first);
    for (int32_t b = warp_blk; b < k_blocks; b += 4) {
      uint4 next_g;
      uint4 next_u;
      if (b + 4 < k_blocks) {
        const int32_t next_first = ((b + 4) << 7) + (lane_in_blk << 4);
        next_g = LoadStreamingU128(g_row + next_first);
        next_u = LoadStreamingU128(u_row + next_first);
      }
      float gw[16];
      float uw[16];
      DecodeFp8E4M3x4(cur_g.x, gw);
      DecodeFp8E4M3x4(cur_g.y, gw + 4);
      DecodeFp8E4M3x4(cur_g.z, gw + 8);
      DecodeFp8E4M3x4(cur_g.w, gw + 12);
      DecodeFp8E4M3x4(cur_u.x, uw);
      DecodeFp8E4M3x4(cur_u.y, uw + 4);
      DecodeFp8E4M3x4(cur_u.z, uw + 8);
      DecodeFp8E4M3x4(cur_u.w, uw + 12);
      const float g_scale = gate_scales[scale_row_base + b];
      const float u_scale = up_scales[scale_row_base + b];
      const float4 x0 = *reinterpret_cast<const float4 *>(s_input + cur_first);
      const float4 x1 = *reinterpret_cast<const float4 *>(s_input + cur_first + 4);
      const float4 x2 = *reinterpret_cast<const float4 *>(s_input + cur_first + 8);
      const float4 x3 = *reinterpret_cast<const float4 *>(s_input + cur_first + 12);
      float g_dot = fmaf(x0.x, gw[0], 0.0F);
      g_dot = fmaf(x0.y, gw[1], g_dot);
      g_dot = fmaf(x0.z, gw[2], g_dot);
      g_dot = fmaf(x0.w, gw[3], g_dot);
      g_dot = fmaf(x1.x, gw[4], g_dot);
      g_dot = fmaf(x1.y, gw[5], g_dot);
      g_dot = fmaf(x1.z, gw[6], g_dot);
      g_dot = fmaf(x1.w, gw[7], g_dot);
      g_dot = fmaf(x2.x, gw[8], g_dot);
      g_dot = fmaf(x2.y, gw[9], g_dot);
      g_dot = fmaf(x2.z, gw[10], g_dot);
      g_dot = fmaf(x2.w, gw[11], g_dot);
      g_dot = fmaf(x3.x, gw[12], g_dot);
      g_dot = fmaf(x3.y, gw[13], g_dot);
      g_dot = fmaf(x3.z, gw[14], g_dot);
      g_dot = fmaf(x3.w, gw[15], g_dot);
      float u_dot = fmaf(x0.x, uw[0], 0.0F);
      u_dot = fmaf(x0.y, uw[1], u_dot);
      u_dot = fmaf(x0.z, uw[2], u_dot);
      u_dot = fmaf(x0.w, uw[3], u_dot);
      u_dot = fmaf(x1.x, uw[4], u_dot);
      u_dot = fmaf(x1.y, uw[5], u_dot);
      u_dot = fmaf(x1.z, uw[6], u_dot);
      u_dot = fmaf(x1.w, uw[7], u_dot);
      u_dot = fmaf(x2.x, uw[8], u_dot);
      u_dot = fmaf(x2.y, uw[9], u_dot);
      u_dot = fmaf(x2.z, uw[10], u_dot);
      u_dot = fmaf(x2.w, uw[11], u_dot);
      u_dot = fmaf(x3.x, uw[12], u_dot);
      u_dot = fmaf(x3.y, uw[13], u_dot);
      u_dot = fmaf(x3.z, uw[14], u_dot);
      u_dot = fmaf(x3.w, uw[15], u_dot);
      gate_acc = fmaf(g_dot, g_scale, gate_acc);
      up_acc = fmaf(u_dot, u_scale, up_acc);
      cur_g = next_g;
      cur_u = next_u;
      cur_first += 512;
    }
  } else {
    for (int32_t b = warp_blk; b < k_blocks; b += 4) {
      const int32_t first = (b << 7) + (lane_in_blk << 4);
      float gw[16];
      float uw[16];
      Load16Fp8AsFloat(g_row + first, g_aligned, gw);
      Load16Fp8AsFloat(u_row + first, u_aligned, uw);
      const float g_scale = gate_scales[scale_row_base + b];
      const float u_scale = up_scales[scale_row_base + b];
      const float g_dot =
          use_smem_input ? Dot16Scalar(s_input + first, gw) : Dot16Scalar(token_in + first, gw);
      const float u_dot =
          use_smem_input ? Dot16Scalar(s_input + first, uw) : Dot16Scalar(token_in + first, uw);
      gate_acc = fmaf(g_dot, g_scale, gate_acc);
      up_acc = fmaf(u_dot, u_scale, up_acc);
    }
  }

  gate_acc = WarpReduceSumFull(gate_acc);
  up_acc = WarpReduceSumFull(up_acc);
  if (lane == 0) {
    const float silu_gate = __fdividef(gate_acc, 1.0F + __expf(-gate_acc));
    intermediate[static_cast<uint64_t>(pair_idx) * intermediate_size + row] = silu_gate * up_acc;
  }
}

// ---------------------------------------------------------------------------
// M = 1..8 Phase 2: Deterministic Fused FP8 Down + router-weighted sum with
// smem intermediate cache and register double-buffered prefetch across top_k.
// Grid: (token_count, (hidden_size + 7) / 8, 1), Block: (32, 8, 1).
// ---------------------------------------------------------------------------
template <typename T>
__global__ __launch_bounds__(256) void MoeFp8DownAccumImpl(
    const float *const __restrict__ intermediate, const int32_t *const __restrict__ expert_ids,
    const float *const __restrict__ expert_weights, const uint8_t *const __restrict__ down_weight,
    const float *const __restrict__ down_scales, const int32_t token_count, const int32_t top_k,
    const int32_t hidden_size, const int32_t intermediate_size, T *const __restrict__ output) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t warp_id = static_cast<int32_t>(threadIdx.y);
  const int32_t out_row =
      static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + warp_id;
  if (token >= token_count) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t tid = warp_id * 32 + lane;
  const uint64_t meta_base = static_cast<uint64_t>(token) * top_k;
  const float *const token_inter =
      intermediate + meta_base * static_cast<uint64_t>(intermediate_size);

  __shared__ float s_inter[4096];
  const int32_t total_inter = top_k * intermediate_size;
  const bool use_smem_inter = total_inter <= 4096;
  if (use_smem_inter) {
    for (int32_t idx = tid; idx < total_inter; idx += 256) {
      s_inter[idx] = token_inter[idx];
    }
    __syncthreads();
  }
  if (out_row >= hidden_size) {
    return;
  }

  const int32_t i_blocks = intermediate_size >> 7;
  const int32_t h_blocks = hidden_size >> 7;
  const int32_t h_blk = out_row >> 7;
  const int32_t warp_blk = lane >> 3;
  const int32_t lane_in_blk = lane & 7;
  const bool is_aligned = (reinterpret_cast<uintptr_t>(down_weight) & 15U) == 0U;

  float lane_total = 0.0F;
  // Fast register-pipelined path for intermediate_size == 512 (i_blocks == 4):
  // Every lane owns 16 contiguous FP8 bytes -> 1 single LoadStreamingU128 per expert,
  // overlapped with decode + FMA of the previous expert.
  if (i_blocks == 4 && is_aligned && use_smem_inter && top_k > 0) {
    const int32_t first = (warp_blk << 7) + (lane_in_blk << 4);
    int32_t cur_expert = expert_ids[meta_base];
    uint4 cur_w = LoadStreamingU128(
        down_weight +
        (static_cast<uint64_t>(cur_expert) * hidden_size + static_cast<uint64_t>(out_row)) *
            512ULL +
        first);
    for (int32_t k = 0; k < top_k; ++k) {
      int32_t next_expert = 0;
      uint4 next_w;
      if (k + 1 < top_k) {
        next_expert = expert_ids[meta_base + k + 1];
        next_w = LoadStreamingU128(
            down_weight +
            (static_cast<uint64_t>(next_expert) * hidden_size + static_cast<uint64_t>(out_row)) *
                512ULL +
            first);
      }
      float dw[16];
      DecodeFp8E4M3x4(cur_w.x, dw);
      DecodeFp8E4M3x4(cur_w.y, dw + 4);
      DecodeFp8E4M3x4(cur_w.z, dw + 8);
      DecodeFp8E4M3x4(cur_w.w, dw + 12);
      const float router_w = expert_weights[meta_base + k];
      const uint64_t scale_idx =
          (static_cast<uint64_t>(cur_expert) * h_blocks + static_cast<uint64_t>(h_blk)) * 4ULL +
          static_cast<uint64_t>(warp_blk);
      const float d_scale = down_scales[scale_idx] * router_w;
      const float *const x_ptr = s_inter + k * 512 + first;
      const float4 x0 = *reinterpret_cast<const float4 *>(x_ptr);
      const float4 x1 = *reinterpret_cast<const float4 *>(x_ptr + 4);
      const float4 x2 = *reinterpret_cast<const float4 *>(x_ptr + 8);
      const float4 x3 = *reinterpret_cast<const float4 *>(x_ptr + 12);
      float dot = fmaf(x0.x, dw[0], 0.0F);
      dot = fmaf(x0.y, dw[1], dot);
      dot = fmaf(x0.z, dw[2], dot);
      dot = fmaf(x0.w, dw[3], dot);
      dot = fmaf(x1.x, dw[4], dot);
      dot = fmaf(x1.y, dw[5], dot);
      dot = fmaf(x1.z, dw[6], dot);
      dot = fmaf(x1.w, dw[7], dot);
      dot = fmaf(x2.x, dw[8], dot);
      dot = fmaf(x2.y, dw[9], dot);
      dot = fmaf(x2.z, dw[10], dot);
      dot = fmaf(x2.w, dw[11], dot);
      dot = fmaf(x3.x, dw[12], dot);
      dot = fmaf(x3.y, dw[13], dot);
      dot = fmaf(x3.z, dw[14], dot);
      dot = fmaf(x3.w, dw[15], dot);
      lane_total = fmaf(dot, d_scale, lane_total);
      cur_expert = next_expert;
      cur_w = next_w;
    }
  } else {
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t expert = expert_ids[meta_base + k];
      const float router_w = expert_weights[meta_base + k];
      const uint64_t row_off =
          (static_cast<uint64_t>(expert) * hidden_size + static_cast<uint64_t>(out_row)) *
          static_cast<uint64_t>(intermediate_size);
      const uint8_t *const d_row = down_weight + row_off;
      const uint64_t scale_base =
          (static_cast<uint64_t>(expert) * h_blocks + static_cast<uint64_t>(h_blk)) *
          static_cast<uint64_t>(i_blocks);
      const float *const x_base = use_smem_inter ? (s_inter + k * intermediate_size)
                                                 : (token_inter + static_cast<uint64_t>(k) *
                                                                      intermediate_size);
      for (int32_t b = warp_blk; b < i_blocks; b += 4) {
        const int32_t first = (b << 7) + (lane_in_blk << 4);
        float dw[16];
        Load16Fp8AsFloat(d_row + first, is_aligned, dw);
        const float d_scale = down_scales[scale_base + b] * router_w;
        const float dot = Dot16Scalar(x_base + first, dw);
        lane_total = fmaf(dot, d_scale, lane_total);
      }
    }
  }

  const float total = WarpReduceSumFull(lane_total);
  if (lane == 0) {
    output[static_cast<uint64_t>(token) * hidden_size + out_row] = FromFloat<T>(total);
  }
}

// ---------------------------------------------------------------------------
// M = 2..8 Speculative Verify: Compact L2-resident expert grouping + weight reuse.
// ---------------------------------------------------------------------------
struct MoeFp8GroupMeta final {
  int32_t unique_count;
  int32_t unique_experts[64];
  uint8_t group_offsets[65];
  uint8_t sorted_pairs[64];
};

template <typename T>
__global__ void MoeFp8BuildGroupMetaImpl(const int32_t *const __restrict__ expert_ids,
                                         const int32_t total_pairs,
                                         MoeFp8GroupMeta *const __restrict__ meta) {
  __shared__ int32_t s_ids[64];
  __shared__ int32_t s_first[64];
  __shared__ uint8_t s_unique_idx[64];
  __shared__ uint8_t s_counts[64];
  __shared__ uint8_t s_offsets[65];
  __shared__ int32_t s_unique_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t my_e = tid < total_pairs ? expert_ids[tid] : -1;
  s_ids[tid] = my_e;
  s_counts[tid] = 0U;
  __syncthreads();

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
  const bool is_first = (tid < total_pairs) && (first_pos == tid);

  const uint32_t mask = __ballot_sync(0xFFFFFFFFU, is_first);
  __shared__ int32_t s_warp0_unique;
  if (tid == 0) {
    s_warp0_unique = __popc(mask);
  }
  __syncthreads();
  const int32_t lane = tid & 31;
  const uint32_t lower_mask = (1U << lane) - 1U;
  if (is_first) {
    const int32_t u_idx = (tid < 32 ? 0 : s_warp0_unique) + __popc(mask & lower_mask);
    s_unique_idx[tid] = static_cast<uint8_t>(u_idx);
    meta->unique_experts[u_idx] = my_e;
  }
  if (tid == 32) {
    const int32_t total_unique = s_warp0_unique + __popc(mask);
    s_unique_count = total_unique;
    meta->unique_count = total_unique;
  }
  __syncthreads();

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

  if (tid < total_pairs) {
    const int32_t u_idx = static_cast<int32_t>(s_unique_idx[first_pos]);
    const int32_t dst = static_cast<int32_t>(s_offsets[u_idx]) + rank_in_group;
    meta->sorted_pairs[dst] = static_cast<uint8_t>(tid);
  }
}

template <typename T>
__global__ __launch_bounds__(256) void MoeFp8GroupedGateUpSwiGLUImpl(
    const T *const __restrict__ input, const MoeFp8GroupMeta *const __restrict__ meta,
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

  const int32_t k_blocks = hidden_size >> 7;
  const int32_t n_blocks = intermediate_size >> 7;
  const uint64_t row_off =
      (static_cast<uint64_t>(expert) * intermediate_size + static_cast<uint64_t>(row)) *
      static_cast<uint64_t>(hidden_size);
  const uint8_t *const g_row = gate_weight + row_off;
  const uint8_t *const u_row = up_weight + row_off;
  const bool g_aligned = (reinterpret_cast<uintptr_t>(g_row) & 15U) == 0U;
  const bool u_aligned = (reinterpret_cast<uintptr_t>(u_row) & 15U) == 0U;
  const uint64_t scale_base =
      (static_cast<uint64_t>(expert) * n_blocks + static_cast<uint64_t>(row >> 7)) *
      static_cast<uint64_t>(k_blocks);

  const int32_t warp_blk = lane >> 3;
  const int32_t lane_in_blk = lane & 7;

  for (int32_t chunk_begin = begin; chunk_begin < end; chunk_begin += 8) {
    const int32_t capped = (end - chunk_begin) <= 8 ? (end - chunk_begin) : 8;
    int32_t pairs[8];
    int32_t tokens[8];
    float gate_acc[8] = {};
    float up_acc[8] = {};
    for (int32_t m = 0; m < capped; ++m) {
      pairs[m] = static_cast<int32_t>(meta->sorted_pairs[chunk_begin + m]);
      tokens[m] = pairs[m] / top_k;
    }

    if (g_aligned && u_aligned && warp_blk < k_blocks) {
      int32_t cur_first = (warp_blk << 7) + (lane_in_blk << 4);
      uint4 cur_g = LoadStreamingU128(g_row + cur_first);
      uint4 cur_u = LoadStreamingU128(u_row + cur_first);
      for (int32_t b = warp_blk; b < k_blocks; b += 4) {
        uint4 next_g;
        uint4 next_u;
        if (b + 4 < k_blocks) {
          const int32_t next_first = ((b + 4) << 7) + (lane_in_blk << 4);
          next_g = LoadStreamingU128(g_row + next_first);
          next_u = LoadStreamingU128(u_row + next_first);
        }
        float gw[16];
        float uw[16];
        DecodeFp8E4M3x4(cur_g.x, gw);
        DecodeFp8E4M3x4(cur_g.y, gw + 4);
        DecodeFp8E4M3x4(cur_g.z, gw + 8);
        DecodeFp8E4M3x4(cur_g.w, gw + 12);
        DecodeFp8E4M3x4(cur_u.x, uw);
        DecodeFp8E4M3x4(cur_u.y, uw + 4);
        DecodeFp8E4M3x4(cur_u.z, uw + 8);
        DecodeFp8E4M3x4(cur_u.w, uw + 12);
        const float g_scale = gate_scales[scale_base + b];
        const float u_scale = up_scales[scale_base + b];
        for (int32_t m = 0; m < capped; ++m) {
          const T *const x_ptr = input + static_cast<uint64_t>(tokens[m]) * hidden_size + cur_first;
          gate_acc[m] = fmaf(Dot16Scalar(x_ptr, gw), g_scale, gate_acc[m]);
          up_acc[m] = fmaf(Dot16Scalar(x_ptr, uw), u_scale, up_acc[m]);
        }
        cur_g = next_g;
        cur_u = next_u;
        cur_first += 512;
      }
    } else {
      for (int32_t b = warp_blk; b < k_blocks; b += 4) {
        const int32_t first = (b << 7) + (lane_in_blk << 4);
        float gw[16];
        float uw[16];
        Load16Fp8AsFloat(g_row + first, g_aligned, gw);
        Load16Fp8AsFloat(u_row + first, u_aligned, uw);
        const float g_scale = gate_scales[scale_base + b];
        const float u_scale = up_scales[scale_base + b];
        for (int32_t m = 0; m < capped; ++m) {
          const T *const x_ptr = input + static_cast<uint64_t>(tokens[m]) * hidden_size + first;
          gate_acc[m] = fmaf(Dot16Scalar(x_ptr, gw), g_scale, gate_acc[m]);
          up_acc[m] = fmaf(Dot16Scalar(x_ptr, uw), u_scale, up_acc[m]);
        }
      }
    }

    for (int32_t m = 0; m < capped; ++m) {
      const float g = WarpReduceSumFull(gate_acc[m]);
      const float u = WarpReduceSumFull(up_acc[m]);
      if (lane == 0) {
        const float silu_g = __fdividef(g, 1.0F + __expf(-g));
        intermediate[static_cast<uint64_t>(pairs[m]) * intermediate_size + row] = silu_g * u;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// M > 8 Prefill: Expert-grouped FP8 Tensor Core MMA (SM89+/SM121) + streaming path.
// ---------------------------------------------------------------------------
struct MoeFp8PrefillMeta final {
  int32_t expert_counts[512];
  int32_t expert_offsets[513];
  int32_t pair_local_rank[8192];
  int32_t sorted_pairs[8192];
};

template <typename T>
__global__ void MoeFp8PrefillPrepareImpl(MoeFp8PrefillMeta *const __restrict__ meta,
                                         const int32_t expert_count) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  if (idx < expert_count) {
    meta->expert_counts[idx] = 0;
  }
}

template <typename T>
__global__ void MoeFp8PrefillCountAndRankImpl(const int32_t *const __restrict__ expert_ids,
                                              const int32_t total_pairs,
                                              MoeFp8PrefillMeta *const __restrict__ meta) {
  const int32_t p = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (p >= total_pairs) {
    return;
  }
  const int32_t expert = expert_ids[p];
  meta->pair_local_rank[p] = atomicAdd(&meta->expert_counts[expert], 1);
}

template <typename T>
__global__ void MoeFp8PrefillPrefixSumImpl(MoeFp8PrefillMeta *const __restrict__ meta,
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
__global__ void MoeFp8PrefillScatterImpl(const int32_t *const __restrict__ expert_ids,
                                         const int32_t total_pairs,
                                         MoeFp8PrefillMeta *const __restrict__ meta) {
  const int32_t p = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (p >= total_pairs) {
    return;
  }
  const int32_t expert = expert_ids[p];
  const int32_t dst = meta->expert_offsets[expert] + meta->pair_local_rank[p];
  meta->sorted_pairs[dst] = p;
}

template <typename T>
__global__ __launch_bounds__(256) void MoeFp8QuantizeRowsImpl(const T *const __restrict__ input,
                                                              const int32_t inner,
                                                              uint8_t *const __restrict__ output,
                                                              float *const __restrict__ scales) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t block = static_cast<int32_t>(blockIdx.x) * 8 + (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t blocks = inner >> 7;
  if (block >= blocks) {
    return;
  }
  const uint64_t first = static_cast<uint64_t>(row) * inner + (block << 7);
  float vals[4];
  float maximum = 1e-12F;
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    vals[p] = ToFloat(input[first + p * 32 + lane]);
    maximum = fmaxf(maximum, fabsf(vals[p]));
  }
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, offset));
  }
  const float scale = maximum * (1.0F / 448.0F);
  const float inv_scale = __fdividef(1.0F, scale);
  if (lane == 0) {
    scales[static_cast<uint64_t>(row) * blocks + block] = scale;
  }
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    output[first + p * 32 + lane] = QuantizeFp8E4M3(vals[p] * inv_scale);
  }
}

// Native FP8 Tensor Core Prefill Gate+Up+SwiGLU:
// Grid: (intermediate_size / 64, expert_count, 1), Block: (128, 1, 1) (4 warps, 16x64 tile).
template <typename T, int32_t kIsAligned>
__global__ __launch_bounds__(128) void MoeFp8PrefillTensorGateUpSwiGLUImpl(
    const uint8_t *const __restrict__ act_fp8, const float *const __restrict__ act_scales,
    const MoeFp8PrefillMeta *const __restrict__ meta,
    const uint8_t *const __restrict__ gate_weight, const float *const __restrict__ gate_scales,
    const uint8_t *const __restrict__ up_weight, const float *const __restrict__ up_scales,
    const int32_t top_k, const int32_t hidden_size, const int32_t intermediate_size,
    float *const __restrict__ intermediate) {
  const int32_t expert = static_cast<int32_t>(blockIdx.y);
  const int32_t begin = meta->expert_offsets[expert];
  const int32_t end = meta->expert_offsets[expert + 1];
  if (begin >= end) {
    return;
  }
  constexpr int32_t kStages = 2;
  constexpr int32_t kSmemStride = 144;
  __shared__ __align__(16) uint8_t smem_a[kStages][16][kSmemStride];
  __shared__ __align__(16) uint8_t smem_g[kStages][64][kSmemStride];
  __shared__ __align__(16) uint8_t smem_u[kStages][64][kSmemStride];
  __shared__ int32_t s_pairs[16];
  __shared__ int32_t s_tokens[16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t warp_col_base = warp * 16;
  const int32_t k_blocks = hidden_size >> 7;
  const int32_t n_blocks = intermediate_size >> 7;
  const uint64_t expert_w_base =
      static_cast<uint64_t>(expert) * intermediate_size * hidden_size;
  const uint64_t expert_s_base =
      (static_cast<uint64_t>(expert) * n_blocks + static_cast<uint64_t>(col_start >> 7)) *
      static_cast<uint64_t>(k_blocks);
  const int32_t local_row_step = tid >> 3;
  const int32_t local_col_bytes = (tid & 7) << 4;

  for (int32_t m_base = begin; m_base < end; m_base += 16) {
    const int32_t m_count = (end - m_base) < 16 ? (end - m_base) : 16;
    if (tid < 16) {
      const int32_t pair = tid < m_count ? meta->sorted_pairs[m_base + tid] : 0;
      s_pairs[tid] = pair;
      s_tokens[tid] = pair / top_k;
    }
    __syncthreads();

    float gate_final[2][4] = {};
    float up_final[2][4] = {};

    const auto load_stage = [&](const int32_t stage, const int32_t k_block) {
      const int32_t k_off = k_block << 7;
      {
        const int32_t r = local_row_step;
        const bool is_valid = r < m_count;
        const int32_t tok = s_tokens[r];
        Copy16Async<1>(&smem_a[stage][r][local_col_bytes],
                       act_fp8 + static_cast<uint64_t>(tok) * hidden_size + k_off + local_col_bytes,
                       is_valid);
      }
#pragma unroll
      for (int32_t col_off = 0; col_off < 64; col_off += 16) {
        const int32_t c = col_off + local_row_step;
        const int32_t g_col = col_start + c;
        const bool is_valid = g_col < intermediate_size;
        const uint64_t off = expert_w_base + static_cast<uint64_t>(g_col) * hidden_size + k_off +
                             local_col_bytes;
        Copy16Async<kIsAligned>(&smem_g[stage][c][local_col_bytes], gate_weight + off, is_valid);
        Copy16Async<kIsAligned>(&smem_u[stage][c][local_col_bytes], up_weight + off, is_valid);
      }
      asm volatile("cp.async.commit_group;");
    };

    load_stage(0, 0);
    if (k_blocks > 1) {
      load_stage(1, 1);
    }

    const int32_t r0 = lane >> 2;
    const int32_t r1 = r0 + 8;
    const int32_t tok0 = s_tokens[r0];
    const int32_t tok1 = s_tokens[r1];

    for (int32_t k_block = 0; k_block < k_blocks; ++k_block) {
      const int32_t stage = k_block & 1;
      if (k_block + 1 < k_blocks) {
        asm volatile("cp.async.wait_group 1;");
      } else {
        asm volatile("cp.async.wait_group 0;");
      }
      __syncthreads();

      float g_blk[2][4] = {};
      float u_blk[2][4] = {};
#pragma unroll
      for (int32_t d = 0; d < 128; d += 32) {
        uint32_t a_frag[4];
        LoadLeft(reinterpret_cast<const __half *>(&smem_a[stage][0][0]), kSmemStride / 2, 0, lane,
                 d / 2, a_frag);
#pragma unroll
        for (int32_t tn = 0; tn < 2; ++tn) {
          uint32_t g_frag[2];
          uint32_t u_frag[2];
          LoadRight(reinterpret_cast<const __half *>(&smem_g[stage][0][0]), kSmemStride / 2,
                    (warp_col_base / 8) + tn, lane, d / 2, g_frag);
          LoadRight(reinterpret_cast<const __half *>(&smem_u[stage][0][0]), kSmemStride / 2,
                    (warp_col_base / 8) + tn, lane, d / 2, u_frag);
          Fp8Mma(a_frag, g_frag, g_blk[tn]);
          Fp8Mma(a_frag, u_frag, u_blk[tn]);
        }
      }

      const float a_s0 = r0 < m_count ? act_scales[static_cast<uint64_t>(tok0) * k_blocks + k_block]
                                      : 0.0F;
      const float a_s1 = r1 < m_count ? act_scales[static_cast<uint64_t>(tok1) * k_blocks + k_block]
                                      : 0.0F;
      const float g_ws = gate_scales[expert_s_base + k_block];
      const float u_ws = up_scales[expert_s_base + k_block];
      const float gs0 = a_s0 * g_ws;
      const float gs1 = a_s1 * g_ws;
      const float us0 = a_s0 * u_ws;
      const float us1 = a_s1 * u_ws;
#pragma unroll
      for (int32_t tn = 0; tn < 2; ++tn) {
        gate_final[tn][0] = fmaf(g_blk[tn][0], gs0, gate_final[tn][0]);
        gate_final[tn][1] = fmaf(g_blk[tn][1], gs0, gate_final[tn][1]);
        gate_final[tn][2] = fmaf(g_blk[tn][2], gs1, gate_final[tn][2]);
        gate_final[tn][3] = fmaf(g_blk[tn][3], gs1, gate_final[tn][3]);
        up_final[tn][0] = fmaf(u_blk[tn][0], us0, up_final[tn][0]);
        up_final[tn][1] = fmaf(u_blk[tn][1], us0, up_final[tn][1]);
        up_final[tn][2] = fmaf(u_blk[tn][2], us1, up_final[tn][2]);
        up_final[tn][3] = fmaf(u_blk[tn][3], us1, up_final[tn][3]);
      }

      __syncthreads();
      if (k_block + 2 < k_blocks) {
        load_stage(stage, k_block + 2);
      }
    }

    const int32_t pair0 = s_pairs[r0];
    const int32_t pair1 = s_pairs[r1];
#pragma unroll
    for (int32_t tn = 0; tn < 2; ++tn) {
      const int32_t c0 = col_start + warp_col_base + tn * 8 + ((lane & 3) << 1);
      if (r0 < m_count && c0 + 1 < intermediate_size) {
        const float g0 = gate_final[tn][0];
        const float g1 = gate_final[tn][1];
        intermediate[static_cast<uint64_t>(pair0) * intermediate_size + c0] =
            __fdividef(g0, 1.0F + __expf(-g0)) * up_final[tn][0];
        intermediate[static_cast<uint64_t>(pair0) * intermediate_size + c0 + 1] =
            __fdividef(g1, 1.0F + __expf(-g1)) * up_final[tn][1];
      }
      if (r1 < m_count && c0 + 1 < intermediate_size) {
        const float g2 = gate_final[tn][2];
        const float g3 = gate_final[tn][3];
        intermediate[static_cast<uint64_t>(pair1) * intermediate_size + c0] =
            __fdividef(g2, 1.0F + __expf(-g2)) * up_final[tn][2];
        intermediate[static_cast<uint64_t>(pair1) * intermediate_size + c0 + 1] =
            __fdividef(g3, 1.0F + __expf(-g3)) * up_final[tn][3];
      }
    }
    __syncthreads();
  }
}

// Native FP8 Tensor Core Prefill Down writing lock-free per-(token, k) weighted slots
// (eliminates cross-SM atomicAdd contention and guarantees 100% bit-exact determinism).
// Grid: (hidden_size / 64, expert_count, 1), Block: (128, 1, 1) (4 warps, 16x64 tile).
template <typename T, int32_t kIsAligned>
__global__ __launch_bounds__(128) void MoeFp8PrefillTensorDownImpl(
    const uint8_t *const __restrict__ inter_fp8, const float *const __restrict__ inter_scales,
    const MoeFp8PrefillMeta *const __restrict__ meta,
    const float *const __restrict__ expert_weights, const uint8_t *const __restrict__ down_weight,
    const float *const __restrict__ down_scales, const int32_t top_k, const int32_t hidden_size,
    const int32_t intermediate_size, float *const __restrict__ down_slots) {
  const int32_t expert = static_cast<int32_t>(blockIdx.y);
  const int32_t begin = meta->expert_offsets[expert];
  const int32_t end = meta->expert_offsets[expert + 1];
  if (begin >= end) {
    return;
  }
  constexpr int32_t kStages = 2;
  constexpr int32_t kSmemStride = 144;
  __shared__ __align__(16) uint8_t smem_a[kStages][16][kSmemStride];
  __shared__ __align__(16) uint8_t smem_b[kStages][64][kSmemStride];
  __shared__ int32_t s_pairs[16];
  __shared__ float s_router_w[16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t warp_col_base = warp * 16;
  const int32_t k_blocks = intermediate_size >> 7;
  const int32_t h_blocks = hidden_size >> 7;
  const uint64_t expert_w_base =
      static_cast<uint64_t>(expert) * hidden_size * intermediate_size;
  const uint64_t expert_s_base =
      (static_cast<uint64_t>(expert) * h_blocks + static_cast<uint64_t>(col_start >> 7)) *
      static_cast<uint64_t>(k_blocks);
  const int32_t local_row_step = tid >> 3;
  const int32_t local_col_bytes = (tid & 7) << 4;

  for (int32_t m_base = begin; m_base < end; m_base += 16) {
    const int32_t m_count = (end - m_base) < 16 ? (end - m_base) : 16;
    if (tid < 16) {
      const int32_t pair = tid < m_count ? meta->sorted_pairs[m_base + tid] : 0;
      s_pairs[tid] = pair;
      s_router_w[tid] = tid < m_count ? expert_weights[pair] : 0.0F;
    }
    __syncthreads();

    float final_acc[2][4] = {};

    const auto load_stage = [&](const int32_t stage, const int32_t k_block) {
      const int32_t k_off = k_block << 7;
      {
        const int32_t r = local_row_step;
        const bool is_valid = r < m_count;
        const int32_t pair = s_pairs[r];
        Copy16Async<1>(&smem_a[stage][r][local_col_bytes],
                       inter_fp8 + static_cast<uint64_t>(pair) * intermediate_size + k_off +
                           local_col_bytes,
                       is_valid);
      }
#pragma unroll
      for (int32_t col_off = 0; col_off < 64; col_off += 16) {
        const int32_t c = col_off + local_row_step;
        const int32_t g_col = col_start + c;
        const bool is_valid = g_col < hidden_size;
        const uint64_t off = expert_w_base + static_cast<uint64_t>(g_col) * intermediate_size +
                             k_off + local_col_bytes;
        Copy16Async<kIsAligned>(&smem_b[stage][c][local_col_bytes], down_weight + off, is_valid);
      }
      asm volatile("cp.async.commit_group;");
    };

    load_stage(0, 0);
    if (k_blocks > 1) {
      load_stage(1, 1);
    }

    const int32_t r0 = lane >> 2;
    const int32_t r1 = r0 + 8;
    const int32_t pair0 = s_pairs[r0];
    const int32_t pair1 = s_pairs[r1];

    for (int32_t k_block = 0; k_block < k_blocks; ++k_block) {
      const int32_t stage = k_block & 1;
      if (k_block + 1 < k_blocks) {
        asm volatile("cp.async.wait_group 1;");
      } else {
        asm volatile("cp.async.wait_group 0;");
      }
      __syncthreads();

      float blk_acc[2][4] = {};
#pragma unroll
      for (int32_t d = 0; d < 128; d += 32) {
        uint32_t a_frag[4];
        LoadLeft(reinterpret_cast<const __half *>(&smem_a[stage][0][0]), kSmemStride / 2, 0, lane,
                 d / 2, a_frag);
#pragma unroll
        for (int32_t tn = 0; tn < 2; ++tn) {
          uint32_t b_frag[2];
          LoadRight(reinterpret_cast<const __half *>(&smem_b[stage][0][0]), kSmemStride / 2,
                    (warp_col_base / 8) + tn, lane, d / 2, b_frag);
          Fp8Mma(a_frag, b_frag, blk_acc[tn]);
        }
      }

      const float ws = down_scales[expert_s_base + k_block];
      const float s0 =
          (r0 < m_count ? inter_scales[static_cast<uint64_t>(pair0) * k_blocks + k_block] : 0.0F) *
          ws;
      const float s1 =
          (r1 < m_count ? inter_scales[static_cast<uint64_t>(pair1) * k_blocks + k_block] : 0.0F) *
          ws;
#pragma unroll
      for (int32_t tn = 0; tn < 2; ++tn) {
        final_acc[tn][0] = fmaf(blk_acc[tn][0], s0, final_acc[tn][0]);
        final_acc[tn][1] = fmaf(blk_acc[tn][1], s0, final_acc[tn][1]);
        final_acc[tn][2] = fmaf(blk_acc[tn][2], s1, final_acc[tn][2]);
        final_acc[tn][3] = fmaf(blk_acc[tn][3], s1, final_acc[tn][3]);
      }

      __syncthreads();
      if (k_block + 2 < k_blocks) {
        load_stage(stage, k_block + 2);
      }
    }

    const float rw0 = s_router_w[r0];
    const float rw1 = s_router_w[r1];
#pragma unroll
    for (int32_t tn = 0; tn < 2; ++tn) {
      const int32_t c0 = col_start + warp_col_base + tn * 8 + ((lane & 3) << 1);
      if (r0 < m_count && c0 + 1 < hidden_size) {
        const uint64_t dst0 = static_cast<uint64_t>(pair0) * hidden_size + c0;
        down_slots[dst0] = rw0 * final_acc[tn][0];
        down_slots[dst0 + 1] = rw0 * final_acc[tn][1];
      }
      if (r1 < m_count && c0 + 1 < hidden_size) {
        const uint64_t dst1 = static_cast<uint64_t>(pair1) * hidden_size + c0;
        down_slots[dst1] = rw1 * final_acc[tn][2];
        down_slots[dst1 + 1] = rw1 * final_acc[tn][3];
      }
    }
    __syncthreads();
  }
}

// Streaming expert-grouped Prefill fallback (for M = 9..31 or pre-SM89 GPUs).
template <typename T>
__global__ __launch_bounds__(256) void MoeFp8PrefillStreamGateUpSwiGLUImpl(
    const T *const __restrict__ input, const MoeFp8PrefillMeta *const __restrict__ meta,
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
  const int32_t k_blocks = hidden_size >> 7;
  const int32_t n_blocks = intermediate_size >> 7;
  const uint64_t row_off =
      (static_cast<uint64_t>(expert) * intermediate_size + static_cast<uint64_t>(row)) *
      static_cast<uint64_t>(hidden_size);
  const uint8_t *const g_row = gate_weight + row_off;
  const uint8_t *const u_row = up_weight + row_off;
  const bool g_aligned = (reinterpret_cast<uintptr_t>(g_row) & 15U) == 0U;
  const bool u_aligned = (reinterpret_cast<uintptr_t>(u_row) & 15U) == 0U;
  const uint64_t scale_base =
      (static_cast<uint64_t>(expert) * n_blocks + static_cast<uint64_t>(row >> 7)) *
      static_cast<uint64_t>(k_blocks);
  const int32_t warp_blk = lane >> 3;
  const int32_t lane_in_blk = lane & 7;

  for (int32_t idx = begin; idx < end; idx += 4) {
    const int32_t chunk = (end - idx) < 4 ? (end - idx) : 4;
    int32_t pairs[4];
    int32_t tokens[4];
    float g_acc[4] = {};
    float u_acc[4] = {};
    for (int32_t m = 0; m < chunk; ++m) {
      pairs[m] = meta->sorted_pairs[idx + m];
      tokens[m] = pairs[m] / top_k;
    }
    for (int32_t b = warp_blk; b < k_blocks; b += 4) {
      const int32_t first = (b << 7) + (lane_in_blk << 4);
      float gw[16];
      float uw[16];
      Load16Fp8AsFloat(g_row + first, g_aligned, gw);
      Load16Fp8AsFloat(u_row + first, u_aligned, uw);
      const float gs = gate_scales[scale_base + b];
      const float us = up_scales[scale_base + b];
      for (int32_t m = 0; m < chunk; ++m) {
        const T *const x_ptr = input + static_cast<uint64_t>(tokens[m]) * hidden_size + first;
        g_acc[m] = fmaf(Dot16Scalar(x_ptr, gw), gs, g_acc[m]);
        u_acc[m] = fmaf(Dot16Scalar(x_ptr, uw), us, u_acc[m]);
      }
    }
    for (int32_t m = 0; m < chunk; ++m) {
      const float g = WarpReduceSumFull(g_acc[m]);
      const float u = WarpReduceSumFull(u_acc[m]);
      if (lane == 0) {
        intermediate[static_cast<uint64_t>(pairs[m]) * intermediate_size + row] =
            __fdividef(g, 1.0F + __expf(-g)) * u;
      }
    }
  }
}

// Deterministic top_k slot reduction (fixed k = 0..top_k-1 order) replacing atomicAdd + finalize.
// Grid: ((hidden_size + 255) / 256, token_count, 1), Block: (256, 1, 1).
template <typename T>
__global__ void MoeFp8ReducePrefillSlotsImpl(const float *const __restrict__ down_slots,
                                             const int32_t token_count, const int32_t top_k,
                                             const int32_t hidden_size,
                                             T *const __restrict__ output) {
  const int32_t col =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + threadIdx.x;
  const int32_t token = static_cast<int32_t>(blockIdx.y);
  if (token >= token_count || col >= hidden_size) {
    return;
  }
  const uint64_t base_pair = static_cast<uint64_t>(token) * top_k;
  float sum = 0.0F;
  for (int32_t k = 0; k < top_k; ++k) {
    sum += down_slots[(base_pair + static_cast<uint64_t>(k)) * hidden_size + col];
  }
  output[static_cast<uint64_t>(token) * hidden_size + col] = FromFloat<T>(sum);
}

} // namespace moe_fp8_kernel
} // namespace kernels
} // namespace omni_runtime

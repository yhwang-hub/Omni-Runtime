#include "Omni-Runtime/kernels/backends/opencl/opencl_register_helper.h"

#include "Omni-Runtime/kernels/ops/attention/batched_prefix_attention_kernel/batched_prefix_attention_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/attention/gated_attention_kernel/gated_attention_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/attention/mha_kernel/mha_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/attention/qsa_kernel/qsa_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/linear/fp8_channel_kernel/fp8_channel_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/linear/fp8_gemm_kernel/fp8_gemm_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/linear/fp8_kernel/fp8_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/linear/fused_ffn_kernel/fused_ffn_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/linear/matmul_kernel/matmul_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/linear/quantized_kernel/quantized_opencl_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace opencl_backend {

bool RegisterOpenCLAttentionLinearOps() {
  using api::OpFamily;
  return RegisterTypedOpenCLOp<backend::Attention>("Attention", OpFamily::kAttention) &&
         RegisterTypedOpenCLOp<backend::BatchedPrefixAttention>("BatchedPrefixAttention",
                                                                OpFamily::kAttention) &&
         RegisterTypedOpenCLOp<backend::MultiHeadAttention>("MultiHeadAttention",
                                                            OpFamily::kAttention) &&
         RegisterTypedOpenCLOp<backend::SplitGatedQuery>("SplitGatedQuery",
                                                         OpFamily::kAttention) &&
         RegisterTypedOpenCLOp<backend::QsaIndexCompress>("QsaIndexCompress",
                                                          OpFamily::kAttention) &&
         RegisterTypedOpenCLOp<backend::QsaSparseAttention>("QsaSparseAttention",
                                                            OpFamily::kAttention) &&
         RegisterTypedOpenCLOp<backend::Linear>("Linear", OpFamily::kLinear) &&
         RegisterTypedOpenCLOp<backend::ParallelLinear>("ParallelLinear", OpFamily::kLinear) &&
         RegisterTypedOpenCLOp<backend::QuantizedLinear>("QuantizedLinear", OpFamily::kLinear) &&
         RegisterTypedOpenCLOp<backend::QuantizeActivation>("QuantizeActivation",
                                                            OpFamily::kLinear) &&
         RegisterTypedOpenCLOp<backend::QuantizedEmbedding>("QuantizedEmbedding",
                                                            OpFamily::kMemory) &&
         RegisterTypedOpenCLOp<backend::Fp8Linear>("Fp8Linear", OpFamily::kLinear) &&
         RegisterTypedOpenCLOp<backend::Fp8GemmLinear>("Fp8GemmLinear", OpFamily::kLinear) &&
         RegisterTypedOpenCLOp<backend::Fp8ChannelLinear>("Fp8ChannelLinear", OpFamily::kLinear) &&
         RegisterTypedOpenCLOp<backend::FusedFfn>("FusedFfn", OpFamily::kLinear);
}

} // namespace opencl_backend
} // namespace kernels
} // namespace omni_runtime

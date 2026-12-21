#include "Omni-Runtime/kernels/backends/cuda/cuda_register_helper.h"

#include "Omni-Runtime/kernels/ops/attention/batched_prefix_attention_kernel/batched_prefix_attention_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/attention/gated_attention_kernel/gated_attention_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/attention/mha_kernel/mha_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/attention/qsa_kernel/qsa_cuda_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {

bool RegisterCudaAttentionOps() {
  using api::OpFamily;
  return RegisterTypedCudaOp<backend::Attention>("Attention", OpFamily::kAttention) &&
         RegisterTypedCudaOp<backend::BatchedPrefixAttention>("BatchedPrefixAttention",
                                                              OpFamily::kAttention) &&
         RegisterTypedCudaOp<backend::MultiHeadAttention>("MultiHeadAttention",
                                                          OpFamily::kAttention) &&
         RegisterTypedCudaOp<backend::SplitGatedQuery>("SplitGatedQuery", OpFamily::kAttention) &&
         RegisterTypedCudaOp<backend::QsaIndexCompress>("QsaIndexCompress", OpFamily::kAttention) &&
         RegisterTypedCudaOp<backend::QsaSparseAttention>("QsaSparseAttention",
                                                          OpFamily::kAttention);
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

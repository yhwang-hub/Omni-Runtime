#include "Omni-Runtime/kernels/backends/cuda/cuda_register_helper.h"

#include "Omni-Runtime/kernels/ops/elementwise/add_kernel/add_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/argmax_kernel/argmax_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/flow_step_kernel/flow_step_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/fourier_action_embed_kernel/fourier_action_embed_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/gated_add_kernel/gated_add_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/geglu_kernel/geglu_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/relu2_kernel/relu2_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/swiglu_kernel/swiglu_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/memory/embedding_kernel/embedding_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/memory/kv_cache_kernel/kv_cache_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/position/mrope_kernel/mrope_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/image_kernel/image_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/vision_encoder_kernel/vision_encoder_cuda_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/vision_encoder_kernel/vision_patch_cuda_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace cuda_backend {

bool RegisterCudaMiscOps() {
  using api::OpFamily;
  return RegisterTypedCudaOp<backend::Add>("Add", OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::Argmax>("Argmax", OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::FlowStep>("FlowStep", OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::FourierActionEmbed>("FourierActionEmbed",
                                                          OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::GatedAdd>("GatedAdd", OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::GeGLU>("GeGLU", OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::MaskedTopPSample>("MaskedTopPSample",
                                                        OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::Relu2>("Relu2", OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::SwiGLU>("SwiGLU", OpFamily::kElementwise) &&
         RegisterTypedCudaOp<backend::Embedding>("Embedding", OpFamily::kMemory) &&
         RegisterTypedCudaOp<backend::AdvanceSequence>("AdvanceSequence", OpFamily::kMemory) &&
         RegisterTypedCudaOp<backend::StoreKvCache>("StoreKvCache", OpFamily::kMemory) &&
         RegisterTypedCudaOp<backend::MultiAxisRope>("MultiAxisRope", OpFamily::kPosition) &&
         RegisterTypedCudaOp<backend::NormalizeRopeCache>("NormalizeRopeCache",
                                                          OpFamily::kPosition) &&
         RegisterTypedCudaOp<backend::AntialiasPositionEmbedding>("AntialiasPositionEmbedding",
                                                                  OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::HwcPatchPreprocess>("HwcPatchPreprocess",
                                                          OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::ImagePatchPreprocess>("ImagePatchPreprocess",
                                                            OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::PairedPatchEmbedding>("PairedPatchEmbedding",
                                                            OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::GridPositionEmbedding>("GridPositionEmbedding",
                                                             OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::Bias>("Bias", OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::BiasResidual>("BiasResidual", OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::GeluBias>("GeluBias", OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::GridQkvRope>("GridQkvRope", OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::PatchEmbedding>("PatchEmbedding", OpFamily::kVision) &&
         RegisterTypedCudaOp<backend::PatchMerge>("PatchMerge", OpFamily::kVision);
}

} // namespace cuda_backend
} // namespace kernels
} // namespace omni_runtime

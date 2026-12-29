#include "Omni-Runtime/kernels/backends/opencl/opencl_register_helper.h"

#include "Omni-Runtime/kernels/ops/elementwise/add_kernel/add_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/argmax_kernel/argmax_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/flow_step_kernel/flow_step_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/fourier_action_embed_kernel/fourier_action_embed_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/gated_add_kernel/gated_add_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/geglu_kernel/geglu_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/relu2_kernel/relu2_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/elementwise/swiglu_kernel/swiglu_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/memory/embedding_kernel/embedding_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/memory/kv_cache_kernel/kv_cache_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/position/mrope_kernel/mrope_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/image_kernel/image_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/vision_encoder_kernel/vision_encoder_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/vision/vision_encoder_kernel/vision_patch_opencl_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace opencl_backend {

bool RegisterOpenCLMiscOps() {
  using api::OpFamily;
  return RegisterTypedOpenCLOp<backend::Add>("Add", OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::Argmax>("Argmax", OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::FlowStep>("FlowStep", OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::FourierActionEmbed>("FourierActionEmbed",
                                                            OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::GatedAdd>("GatedAdd", OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::GeGLU>("GeGLU", OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::MaskedTopPSample>("MaskedTopPSample",
                                                          OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::Relu2>("Relu2", OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::SwiGLU>("SwiGLU", OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::Embedding>("Embedding", OpFamily::kMemory) &&
         RegisterTypedOpenCLOp<backend::AdvanceSequence>("AdvanceSequence", OpFamily::kMemory) &&
         RegisterTypedOpenCLOp<backend::StoreKvCache>("StoreKvCache", OpFamily::kMemory) &&
         RegisterTypedOpenCLOp<backend::MultiAxisRope>("MultiAxisRope", OpFamily::kPosition) &&
         RegisterTypedOpenCLOp<backend::NormalizeRopeCache>("NormalizeRopeCache",
                                                            OpFamily::kPosition) &&
         RegisterTypedOpenCLOp<backend::AntialiasPositionEmbedding>("AntialiasPositionEmbedding",
                                                                    OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::HwcPatchPreprocess>("HwcPatchPreprocess",
                                                            OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::ImagePatchPreprocess>("ImagePatchPreprocess",
                                                              OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::PairedPatchEmbedding>("PairedPatchEmbedding",
                                                              OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::GridPositionEmbedding>("GridPositionEmbedding",
                                                               OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::Bias>("Bias", OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::BiasResidual>("BiasResidual", OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::GeluBias>("GeluBias", OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::GridQkvRope>("GridQkvRope", OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::PatchEmbedding>("PatchEmbedding", OpFamily::kVision) &&
         RegisterTypedOpenCLOp<backend::PatchMerge>("PatchMerge", OpFamily::kVision);
}

} // namespace opencl_backend
} // namespace kernels
} // namespace omni_runtime

#include "Omni-Runtime/kernels/backends/opencl/opencl_register_helper.h"

#include "Omni-Runtime/kernels/ops/moe/moe_fp8_kernel/moe_fp8_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/moe/moe_kernel/moe_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/norm/adarms_kernel/adarms_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/norm/hyper_connection_kernel/hyper_connection_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/norm/layernorm_kernel/layernorm_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/ssm/delta_net_kernel/delta_net_opencl_runtime.h"
#include "Omni-Runtime/kernels/ops/ssm/ple_kernel/ple_opencl_runtime.h"

namespace omni_runtime {
namespace kernels {
namespace opencl_backend {

bool RegisterOpenCLMoeNormSsmOps() {
  using api::OpFamily;
  return RegisterTypedOpenCLOp<backend::MoeTopkRouter>("MoeTopkRouter", OpFamily::kMoe) &&
         RegisterTypedOpenCLOp<backend::MoeNvfp4Ffn>("MoeNvfp4Ffn", OpFamily::kMoe) &&
         RegisterTypedOpenCLOp<backend::MoeFp8Ffn>("MoeFp8Ffn", OpFamily::kMoe) &&
         RegisterTypedOpenCLOp<backend::SharedExpertGateAdd>("SharedExpertGateAdd",
                                                             OpFamily::kMoe) &&
         RegisterTypedOpenCLOp<backend::RmsNorm>("RmsNorm", OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::ResidualRmsNorm>("ResidualRmsNorm",
                                                         OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::LayerNorm>("LayerNorm", OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::AdaRmsNorm>("AdaRmsNorm", OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::HyperConnectionExpand>("HyperConnectionExpand",
                                                               OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::GroupedRmsNorm>("GroupedRmsNorm",
                                                        OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::HyperConnectionSiluScale>("HyperConnectionSiluScale",
                                                                  OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::HyperConnectionMixReduce>("HyperConnectionMixReduce",
                                                                  OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::HyperConnectionCombine>("HyperConnectionCombine",
                                                                OpFamily::kNormalization) &&
         RegisterTypedOpenCLOp<backend::CausalConv1d>("CausalConv1d", OpFamily::kSsm) &&
         RegisterTypedOpenCLOp<backend::GatedDeltaNet>("GatedDeltaNet", OpFamily::kSsm) &&
         RegisterTypedOpenCLOp<backend::SigmoidGate>("SigmoidGate", OpFamily::kElementwise) &&
         RegisterTypedOpenCLOp<backend::PartialMultiAxisRope>("PartialMultiAxisRope",
                                                              OpFamily::kPosition) &&
         RegisterTypedOpenCLOp<backend::PleNgramLookup>("PleNgramLookup", OpFamily::kSsm) &&
         RegisterTypedOpenCLOp<backend::PleGateValue>("PleGateValue", OpFamily::kSsm) &&
         RegisterTypedOpenCLOp<backend::DilatedCausalConv1dAdd>("DilatedCausalConv1dAdd",
                                                                OpFamily::kSsm);
}

} // namespace opencl_backend
} // namespace kernels
} // namespace omni_runtime

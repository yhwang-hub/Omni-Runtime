#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/attention/qsa_kernel/qsa_cuda_runtime.h"
#include "kernels/ops/attention/qsa_kernel/qsa_opencl_runtime.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

TEST(QsaValidationTest, RejectsInvalidArguments) {
  backend::OpenCLInvocation call;
  backend::QsaIndexCompress compress_op{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::QsaIndexCompress>::Make(compress_op, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::QsaIndexCompress>::Make(compress_op, nullptr));

  backend::QsaSparseAttention attn_op{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::QsaSparseAttention>::Make(attn_op, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::QsaSparseAttention>::Make(attn_op, nullptr));
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

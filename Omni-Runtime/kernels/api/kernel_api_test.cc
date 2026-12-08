#include <cstdint>
#include <cstdlib>
#include <vector>

#include "gtest/gtest.h"

#include "Omni-Runtime/kernels/api/kernel_registry.h"
#include "Omni-Runtime/kernels/api/kernel_workspace.h"
#include "Omni-Runtime/kernels/common/cpu/reference_ops.h"

namespace omni_runtime {
namespace kernels {
namespace api {
namespace {

bool HostAlloc(const size_t size_bytes, backend::DeviceView *const view) {
  if (size_bytes == 0U || view == nullptr) {
    return false;
  }
  void *const ptr = std::malloc(size_bytes);
  if (ptr == nullptr) {
    return false;
  }
  view->data = ptr;
  view->offset_bytes = 0U;
  view->size_bytes = size_bytes;
  view->backend_kind = backend::BackendKind::kOpenCL;
  return true;
}

bool HostFree(const backend::DeviceView &view) {
  if (view.data != nullptr) {
    std::free(view.data);
  }
  return true;
}

TEST(KernelWorkspaceArenaTest, ReusesGrowsAndReleasesWorkspaces) {
  KernelWorkspaceArena arena(backend::BackendKind::kOpenCL, &HostAlloc, &HostFree);
  EXPECT_EQ(arena.backend_kind(), backend::BackendKind::kOpenCL);
  EXPECT_EQ(arena.total_allocated_bytes(), 0U);
  EXPECT_EQ(arena.entry_count(), 0U);

  backend::DeviceView first;
  ASSERT_TRUE(arena.AcquireWorkspace("moe_meta", 512U, &first));
  ASSERT_TRUE(first.IsValid());
  EXPECT_EQ(first.size_bytes, 512U);
  EXPECT_EQ(arena.total_allocated_bytes(), 512U);
  EXPECT_EQ(arena.entry_count(), 1U);

  backend::DeviceView reused;
  ASSERT_TRUE(arena.AcquireWorkspace("moe_meta", 256U, &reused));
  EXPECT_EQ(reused.data, first.data);
  EXPECT_EQ(reused.size_bytes, 256U);
  EXPECT_EQ(arena.total_allocated_bytes(), 512U);

  backend::DeviceView grown;
  ASSERT_TRUE(arena.AcquireWorkspace("moe_meta", 2048U, &grown));
  ASSERT_TRUE(grown.IsValid());
  EXPECT_EQ(grown.size_bytes, 2048U);
  EXPECT_EQ(arena.total_allocated_bytes(), 2048U);
  EXPECT_EQ(arena.entry_count(), 1U);

  EXPECT_FALSE(arena.AcquireWorkspace("", 64U, &grown));
  EXPECT_FALSE(arena.AcquireWorkspace("moe_meta", 0U, &grown));
  EXPECT_FALSE(arena.AcquireWorkspace("moe_meta", 64U, nullptr));

  ASSERT_TRUE(arena.ReleaseAll());
  EXPECT_EQ(arena.total_allocated_bytes(), 0U);
  EXPECT_EQ(arena.entry_count(), 0U);
}

TEST(KernelRegistryTest, RegistersQueriesAndFiltersByBackendAndFamily) {
  KernelRegistry &registry = KernelRegistry::Instance();
  ASSERT_TRUE(registry.Clear());

  KernelDescriptor cuda_moe;
  cuda_moe.op_name = "MoeNvfp4Ffn";
  cuda_moe.op_family = OpFamily::kMoe;
  cuda_moe.backend_kind = backend::BackendKind::kCuda;
  cuda_moe.supported_dtypes = {backend::ScalarType::kBFloat16, backend::ScalarType::kFloat16};
  cuda_moe.is_graph_capture_safe = true;
  ASSERT_TRUE(registry.Register(cuda_moe));

  KernelDescriptor opencl_moe = cuda_moe;
  opencl_moe.backend_kind = backend::BackendKind::kOpenCL;
  opencl_moe.supported_dtypes = {backend::ScalarType::kFloat32, backend::ScalarType::kFloat16};
  ASSERT_TRUE(registry.Register(opencl_moe));

  KernelDescriptor cuda_qsa;
  cuda_qsa.op_name = "QsaSparseAttention";
  cuda_qsa.op_family = OpFamily::kAttention;
  cuda_qsa.backend_kind = backend::BackendKind::kCuda;
  cuda_qsa.supported_dtypes = {backend::ScalarType::kBFloat16};
  ASSERT_TRUE(registry.Register(cuda_qsa));

  EXPECT_EQ(registry.Count(), 3U);
  EXPECT_TRUE(registry.HasOperator("MoeNvfp4Ffn", backend::BackendKind::kCuda));
  EXPECT_TRUE(registry.HasOperator("MoeNvfp4Ffn", backend::BackendKind::kOpenCL));
  EXPECT_FALSE(registry.HasOperator("QsaSparseAttention", backend::BackendKind::kOpenCL));
  EXPECT_TRUE(registry.SupportsDtype("MoeNvfp4Ffn", backend::BackendKind::kCuda,
                                     backend::ScalarType::kBFloat16));
  EXPECT_FALSE(registry.SupportsDtype("MoeNvfp4Ffn", backend::BackendKind::kOpenCL,
                                      backend::ScalarType::kBFloat16));

  KernelDescriptor found;
  ASSERT_TRUE(registry.Find("QsaSparseAttention", backend::BackendKind::kCuda, &found));
  EXPECT_EQ(found.op_family, OpFamily::kAttention);
  EXPECT_FALSE(registry.Find("MissingOp", backend::BackendKind::kCuda, &found));

  std::vector<KernelDescriptor> cuda_ops;
  ASSERT_TRUE(registry.ListByBackend(backend::BackendKind::kCuda, &cuda_ops));
  EXPECT_EQ(cuda_ops.size(), 2U);

  std::vector<KernelDescriptor> moe_ops;
  ASSERT_TRUE(registry.ListByFamily(OpFamily::kMoe, &moe_ops));
  EXPECT_EQ(moe_ops.size(), 2U);

  KernelDescriptor invalid;
  EXPECT_FALSE(registry.Register(invalid));
}

TEST(CpuReferenceOpsTest, ComputesRmsNormSwiGluSoftmaxAndLinear) {
  const std::vector<float> x = {3.0F, 4.0F};
  const std::vector<float> w = {1.0F, 2.0F};
  std::vector<float> rms_out(2U, 0.0F);
  ASSERT_TRUE(cpu_reference::RmsNorm(x.data(), w.data(), 1, 2, 1e-6F, rms_out.data()));
  // rms = sqrt((9+16)/2) = sqrt(12.5) = 3.535534
  EXPECT_NEAR(rms_out[0], 3.0F / 3.535534F, 1e-4F);
  EXPECT_NEAR(rms_out[1], 8.0F / 3.535534F, 1e-4F);

  const std::vector<float> gate = {0.0F, 1.0F};
  const std::vector<float> up = {2.0F, 3.0F};
  std::vector<float> swiglu_out(2U, 0.0F);
  ASSERT_TRUE(cpu_reference::SwiGLU(gate.data(), up.data(), 2U, swiglu_out.data()));
  EXPECT_NEAR(swiglu_out[0], 0.0F, 1e-5F);
  EXPECT_NEAR(swiglu_out[1], (1.0F / (1.0F + std::exp(-1.0F))) * 3.0F, 1e-5F);

  const std::vector<float> logits = {1.0F, 1.0F};
  std::vector<float> probs(2U, 0.0F);
  ASSERT_TRUE(cpu_reference::Softmax(logits.data(), 1, 2, probs.data()));
  EXPECT_NEAR(probs[0], 0.5F, 1e-5F);
  EXPECT_NEAR(probs[1], 0.5F, 1e-5F);

  const std::vector<float> mat_x = {1.0F, 2.0F, 3.0F};
  const std::vector<float> mat_w = {4.0F, 5.0F, 6.0F, 1.0F, 0.0F, -1.0F};
  std::vector<float> mat_out(2U, 0.0F);
  ASSERT_TRUE(cpu_reference::Linear(mat_x.data(), mat_w.data(), 1, 3, 2, mat_out.data()));
  EXPECT_NEAR(mat_out[0], 32.0F, 1e-5F);
  EXPECT_NEAR(mat_out[1], -2.0F, 1e-5F);
}

} // namespace
} // namespace api
} // namespace kernels
} // namespace omni_runtime

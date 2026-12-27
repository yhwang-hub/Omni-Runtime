#include <cmath>
#include <cstdint>
#include <vector>

#include "Omni-Runtime/backend/backend_compute_define.h"
#include "kernels/backend_test_utils.h"
#include "kernels/ops/attention/qsa_kernel/qsa_cuda_runtime.h"
#include "kernels/ops/attention/qsa_kernel/qsa_opencl_runtime.h"

namespace omni_runtime::kernels::backend_runtime_test {
namespace {

class QsaCudaKernelTest : public test::KernelTestFixture {};

TEST(QsaValidationTest, RejectsInvalidArguments) {
  backend::OpenCLInvocation call;
  backend::QsaIndexCompress compress_op{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::QsaIndexCompress>::Make(compress_op, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::QsaIndexCompress>::Make(compress_op, nullptr));

  backend::QsaSparseAttention attn_op{};
  EXPECT_FALSE(runtime::OpenCLOperator<backend::QsaSparseAttention>::Make(attn_op, &call));
  EXPECT_FALSE(runtime::OpenCLOperator<backend::QsaSparseAttention>::Make(attn_op, nullptr));
}

TEST_F(QsaCudaKernelTest, Stage1RetrievesLongContextNeedleBeyond8KAndMatchesDecodeVerify) {
  constexpr int32_t kCachedTokens = 10000;
  constexpr int32_t kCompressRatio = 4;
  constexpr int32_t kIndexerBudget = 2048;
  constexpr int32_t kQueryHeads = 8;
  constexpr int32_t kKvHeads = 2;
  constexpr int32_t kHeadDim = 256;
  constexpr int32_t kIndexHeads = 2;
  constexpr int32_t kIndexHeadDim = 32;
  constexpr int32_t kNeedleBlock = 100;
  constexpr int32_t kNeedleToken = kNeedleBlock * kCompressRatio;
  constexpr float kNeedleValue = 7.0f;

  std::vector<float> key_cache(static_cast<size_t>(kCachedTokens) * kKvHeads * kHeadDim, 0.0f);
  std::vector<float> value_cache(static_cast<size_t>(kCachedTokens) * kKvHeads * kHeadDim, 0.0f);
  for (int32_t h = 0; h < kKvHeads; ++h) {
    const size_t base = (static_cast<size_t>(kNeedleToken) * kKvHeads + h) * kHeadDim;
    for (int32_t d = 0; d < kHeadDim; ++d) {
      key_cache[base + d] = 1.0f;
      value_cache[base + d] = kNeedleValue;
    }
  }

  const int32_t num_comp_blocks = kCachedTokens / kCompressRatio;
  std::vector<float> comp_k(static_cast<size_t>(num_comp_blocks) * kIndexHeadDim, 0.0f);
  for (int32_t d = 0; d < kIndexHeadDim; ++d) {
    comp_k[static_cast<size_t>(kNeedleBlock) * kIndexHeadDim + d] = 4.0f;
  }

  std::vector<float> query_m1(static_cast<size_t>(kQueryHeads) * kHeadDim, 1.0f);
  std::vector<float> index_q_m1(static_cast<size_t>(kIndexHeads) * kIndexHeadDim, 1.0f);
  std::vector<float> query_m2(2U * kQueryHeads * kHeadDim, 1.0f);
  std::vector<float> index_q_m2(2U * kIndexHeads * kIndexHeadDim, 1.0f);

  const auto key_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), key_cache);
  const auto val_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), value_cache);
  const auto comp_k_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), comp_k);
  const auto q1_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), query_m1);
  const auto iq1_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), index_q_m1);
  const auto out1_buf = memory::Buffer::CreateDeviceBuffer<float>(backend(), query_m1.size());
  const auto q2_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), query_m2);
  const auto iq2_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), index_q_m2);
  const auto out2_buf = memory::Buffer::CreateDeviceBuffer<float>(backend(), query_m2.size());
  const auto partials_buf =
      memory::Buffer::CreateDeviceBuffer<float>(backend(), 2U * kQueryHeads * 24U * 258U);

  backend::QsaSparseAttention op_m1{};
  op_m1.query = q1_buf->view();
  op_m1.index_q = iq1_buf->view();
  op_m1.key_cache = key_buf->view();
  op_m1.value_cache = val_buf->view();
  op_m1.compressed_k_cache = comp_k_buf->view();
  op_m1.decode_partials = partials_buf->view();
  op_m1.output = out1_buf->view();
  op_m1.query_token_count = 1;
  op_m1.query_head_count = kQueryHeads;
  op_m1.key_value_head_count = kKvHeads;
  op_m1.cached_token_count = kCachedTokens;
  op_m1.start_position = kCachedTokens - 1;
  op_m1.head_dim = kHeadDim;
  op_m1.index_n_heads = kIndexHeads;
  op_m1.index_head_dim = kIndexHeadDim;
  op_m1.indexer_budget = kIndexerBudget;
  op_m1.compress_ratio = kCompressRatio;

  ASSERT_TRUE((runtime::CudaOperator<float, backend::QsaSparseAttention>::Launch(op_m1)));
  ASSERT_TRUE(Sync());
  std::vector<float> actual_m1(query_m1.size(), 0.0f);
  ASSERT_TRUE(out1_buf->CopyDataToVector(&actual_m1));
  EXPECT_GT(actual_m1[0], 6.5f);
  EXPECT_LT(std::fabs(actual_m1[0] - kNeedleValue), 0.1f);

  backend::QsaSparseAttention op_m2 = op_m1;
  op_m2.query = q2_buf->view();
  op_m2.index_q = iq2_buf->view();
  op_m2.output = out2_buf->view();
  op_m2.query_token_count = 2;
  op_m2.start_position = kCachedTokens - 2;

  ASSERT_TRUE((runtime::CudaOperator<float, backend::QsaSparseAttention>::Launch(op_m2)));
  ASSERT_TRUE(Sync());
  std::vector<float> actual_m2(query_m2.size(), 0.0f);
  ASSERT_TRUE(out2_buf->CopyDataToVector(&actual_m2));
  const size_t last_token_offset = static_cast<size_t>(kQueryHeads) * kHeadDim;
  for (size_t i = 0U; i < last_token_offset; ++i) {
    EXPECT_NEAR(actual_m2[last_token_offset + i], actual_m1[i], 1.0e-4f);
  }

  // Also verify M=8 Multi-Query Shared-K path matches M=1 on the final query position.
  std::vector<float> query_m8(8U * kQueryHeads * kHeadDim, 1.0f);
  std::vector<float> index_q_m8(8U * kIndexHeads * kIndexHeadDim, 1.0f);
  const auto q8_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), query_m8);
  const auto iq8_buf = memory::Buffer::CreateDeviceBufferFromVector(backend(), index_q_m8);
  const auto out8_buf = memory::Buffer::CreateDeviceBuffer<float>(backend(), query_m8.size());
  const auto partials8_buf =
      memory::Buffer::CreateDeviceBuffer<float>(backend(), 8U * kQueryHeads * 16U * 258U);
  backend::QsaSparseAttention op_m8 = op_m1;
  op_m8.query = q8_buf->view();
  op_m8.index_q = iq8_buf->view();
  op_m8.decode_partials = partials8_buf->view();
  op_m8.output = out8_buf->view();
  op_m8.query_token_count = 8;
  op_m8.start_position = kCachedTokens - 8;
  ASSERT_TRUE((runtime::CudaOperator<float, backend::QsaSparseAttention>::Launch(op_m8)));
  ASSERT_TRUE(Sync());
  std::vector<float> actual_m8(query_m8.size(), 0.0f);
  ASSERT_TRUE(out8_buf->CopyDataToVector(&actual_m8));
  const size_t m8_last_offset = 7U * last_token_offset;
  for (size_t i = 0U; i < last_token_offset; ++i) {
    EXPECT_NEAR(actual_m8[m8_last_offset + i], actual_m1[i], 1.0e-4f);
  }
}

} // namespace
} // namespace omni_runtime::kernels::backend_runtime_test

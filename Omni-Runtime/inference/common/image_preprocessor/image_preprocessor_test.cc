#include "Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace omni_runtime {
namespace inference {
namespace {

class ImagePreprocessorTest : public ::testing::Test {
protected:
  void SetUp() override {
    path_ = std::filesystem::path(::testing::TempDir()) /
            ("omni_image_" +
             std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
  }

  void TearDown() override {
    std::error_code error;
    std::filesystem::remove(path_, error);
    EXPECT_FALSE(error) << error.message();
  }

  bool WriteImage(const std::vector<uint8_t> &bytes) {
    std::ofstream stream(path_, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    return stream.good();
  }

  std::filesystem::path path_;
};

TEST_F(ImagePreprocessorTest, LoadsRgbWithoutChangingChannelOrder) {
  ASSERT_TRUE(
      WriteImage({'P', '6', '\n', '2', ' ', '1', '\n', '2', '5', '5', '\n', 255, 0, 7, 1, 128, 0}));
  std::vector<uint8_t> pixels;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  ASSERT_TRUE(ImagePreprocessor::LoadImage(path_.string(), &pixels, &width_pixels, &height_pixels));
  EXPECT_EQ(width_pixels, 2);
  EXPECT_EQ(height_pixels, 1);
  EXPECT_EQ(pixels, (std::vector<uint8_t>{255, 0, 7, 1, 128, 0}));
}

TEST_F(ImagePreprocessorTest, ConvertsGrayscaleToRgb) {
  ASSERT_TRUE(WriteImage({'P', '5', '\n', '2', ' ', '1', '\n', '2', '5', '5', '\n', 0, 127}));
  std::vector<uint8_t> pixels;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  ASSERT_TRUE(ImagePreprocessor::LoadImage(path_.string(), &pixels, &width_pixels, &height_pixels));
  EXPECT_EQ(width_pixels, 2);
  EXPECT_EQ(height_pixels, 1);
  EXPECT_EQ(pixels, (std::vector<uint8_t>{0, 0, 0, 127, 127, 127}));
}

TEST_F(ImagePreprocessorTest, LoadsJpegUsingRgbStorage) {
  const char *const test_srcdir = std::getenv("TEST_SRCDIR");
  const std::filesystem::path path =
      test_srcdir == nullptr
          ? std::filesystem::path("test/inference/demo.jpeg")
          : std::filesystem::path(test_srcdir) / "_main/test/inference/demo.jpeg";
  std::vector<uint8_t> pixels;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  for (const bool use_stb_decoder : {false, true}) {
    ASSERT_TRUE(ImagePreprocessor::LoadImage(path.string(), use_stb_decoder, &pixels, &width_pixels,
                                             &height_pixels));
    EXPECT_EQ(width_pixels, 2048);
    EXPECT_EQ(height_pixels, 1365);
    ASSERT_EQ(pixels.size(), 2048U * 1365U * 3U);
    EXPECT_EQ(pixels[0], 181U);
    EXPECT_EQ(pixels[1], 197U);
    EXPECT_EQ(pixels[2], 194U);
  }
}

TEST_F(ImagePreprocessorTest, RejectsMissingAndCorruptImagesWithoutChangingOutputs) {
  std::vector<uint8_t> pixels = {42};
  int32_t width_pixels = 7;
  int32_t height_pixels = 9;
  EXPECT_FALSE(
      ImagePreprocessor::LoadImage(path_.string(), &pixels, &width_pixels, &height_pixels));
  ASSERT_TRUE(WriteImage({0, 1, 2, 3}));
  EXPECT_FALSE(
      ImagePreprocessor::LoadImage(path_.string(), &pixels, &width_pixels, &height_pixels));
  ASSERT_TRUE(WriteImage({0xFF, 0xD8, 0xFF, 0xD9}));
  EXPECT_FALSE(
      ImagePreprocessor::LoadImage(path_.string(), &pixels, &width_pixels, &height_pixels));
  EXPECT_EQ(pixels, (std::vector<uint8_t>{42}));
  EXPECT_EQ(width_pixels, 7);
  EXPECT_EQ(height_pixels, 9);
}

TEST_F(ImagePreprocessorTest, RejectsNullOutputs) {
  std::vector<uint8_t> pixels;
  int32_t width_pixels = 0;
  int32_t height_pixels = 0;
  EXPECT_FALSE(ImagePreprocessor::LoadImage("", nullptr, &width_pixels, &height_pixels));
  EXPECT_FALSE(ImagePreprocessor::LoadImage("", &pixels, nullptr, &height_pixels));
  EXPECT_FALSE(ImagePreprocessor::LoadImage("", &pixels, &width_pixels, nullptr));
  EXPECT_FALSE(ImagePreprocessor::MakeGrid(32, 32, 16, 2, nullptr));
}

TEST(ImagePatchGridTest, PreservesQwen3VlReferenceDimensions) {
  ImagePatchGrid grid;
  ASSERT_TRUE(ImagePreprocessor::MakeGrid(2048, 1365, 16, 2, &grid));
  EXPECT_EQ(grid.width_patches, 128);
  EXPECT_EQ(grid.height_patches, 86);
  EXPECT_EQ(grid.token_count, 11008);
  EXPECT_EQ(grid.merged_token_count, 2752);
}

TEST(ImagePatchGridTest, AlignsTinyAndAlreadyAlignedImages) {
  ImagePatchGrid grid;
  ASSERT_TRUE(ImagePreprocessor::MakeGrid(1, 1, 14, 2, &grid));
  EXPECT_EQ(grid.width_patches, 2);
  EXPECT_EQ(grid.height_patches, 2);
  EXPECT_EQ(grid.merged_token_count, 1);
  ASSERT_TRUE(ImagePreprocessor::MakeGrid(56, 28, 14, 2, &grid));
  EXPECT_EQ(grid.width_patches, 4);
  EXPECT_EQ(grid.height_patches, 2);
  EXPECT_EQ(grid.token_count, 8);
  EXPECT_EQ(grid.merged_token_count, 2);
}

TEST(ImagePatchGridTest, RejectsInvalidAndOverflowingDimensionsWithoutChangingOutputs) {
  ImagePatchGrid grid;
  grid.token_count = 42;
  constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
  EXPECT_FALSE(ImagePreprocessor::MakeGrid(0, 32, 16, 2, &grid));
  EXPECT_FALSE(ImagePreprocessor::MakeGrid(32, -1, 16, 2, &grid));
  EXPECT_FALSE(ImagePreprocessor::MakeGrid(32, 32, 0, 2, &grid));
  EXPECT_FALSE(ImagePreprocessor::MakeGrid(32, 32, 16, -1, &grid));
  EXPECT_FALSE(ImagePreprocessor::MakeGrid(kMax, 32, 16, 2, &grid));
  EXPECT_FALSE(ImagePreprocessor::MakeGrid(32, 32, kMax, kMax, &grid));
  EXPECT_FALSE(ImagePreprocessor::MakeGrid(65536, 65536, 1, 1, &grid));
  EXPECT_EQ(grid.token_count, 42);
}

TEST(ImagePatchGridTest, BoundsOversizedImagesAndResizesRgbBilinear) {
  ImagePatchGrid grid;
  // Within budget: unchanged from MakeGrid.
  ASSERT_TRUE(ImagePreprocessor::MakeBoundedGrid(2048, 1365, 16, 2, 3072, &grid));
  EXPECT_EQ(grid.merged_token_count, 2752);

  // Oversized 6400x4800 (~30,000 merged tokens) clamped proportionally within 2048 tokens.
  ASSERT_TRUE(ImagePreprocessor::MakeBoundedGrid(6400, 4800, 16, 2, 2048, &grid));
  EXPECT_LE(grid.merged_token_count, 2048);
  EXPECT_GT(grid.merged_token_count, 1800);
  EXPECT_EQ(grid.width_patches % 2, 0);
  EXPECT_EQ(grid.height_patches % 2, 0);

  // Constant color image remains exact after ResizeRgbBilinear.
  std::vector<uint8_t> src(4U * 4U * 3U);
  for (size_t i = 0U; i < 16U; ++i) {
    src[i * 3U + 0U] = 12U;
    src[i * 3U + 1U] = 134U;
    src[i * 3U + 2U] = 245U;
  }
  std::vector<uint8_t> dst;
  ASSERT_TRUE(ImagePreprocessor::ResizeRgbBilinear(src, 4, 4, 2, 2, &dst));
  ASSERT_EQ(dst.size(), 2U * 2U * 3U);
  for (size_t i = 0U; i < 4U; ++i) {
    EXPECT_EQ(dst[i * 3U + 0U], 12U);
    EXPECT_EQ(dst[i * 3U + 1U], 134U);
    EXPECT_EQ(dst[i * 3U + 2U], 245U);
  }

  // Constant color image remains exact after ResizeRgbBicubic and preserves high-contrast edges.
  std::vector<uint8_t> bicubic_dst;
  ASSERT_TRUE(ImagePreprocessor::ResizeRgbBicubic(src, 4, 4, 2, 2, &bicubic_dst));
  ASSERT_EQ(bicubic_dst.size(), 2U * 2U * 3U);
  for (size_t i = 0U; i < 4U; ++i) {
    EXPECT_EQ(bicubic_dst[i * 3U + 0U], 12U);
    EXPECT_EQ(bicubic_dst[i * 3U + 1U], 134U);
    EXPECT_EQ(bicubic_dst[i * 3U + 2U], 245U);
  }

  std::vector<uint8_t> step_src(8U * 4U * 3U, 0U);
  for (int32_t y = 0; y < 4; ++y) {
    for (int32_t x = 4; x < 8; ++x) {
      const size_t idx = (static_cast<size_t>(y) * 8U + static_cast<size_t>(x)) * 3U;
      step_src[idx + 0U] = 240U;
      step_src[idx + 1U] = 240U;
      step_src[idx + 2U] = 240U;
    }
  }
  ASSERT_TRUE(ImagePreprocessor::ResizeRgbBicubic(step_src, 8, 4, 4, 2, &bicubic_dst));
  ASSERT_EQ(bicubic_dst.size(), 4U * 2U * 3U);
  EXPECT_LE(bicubic_dst[0U], 5U);
  EXPECT_GE(bicubic_dst[(3U) * 3U], 235U);
}

} // namespace
} // namespace inference
} // namespace omni_runtime

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ImageWithUnreadableMipLevel.h"
#include "InMemoryFileSystem.h"
#include "TestUtils.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/IO/ImageIO.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/KernelUtils.cuh"
#include "flux/Optix/OptixImagePool.h"
#include "flux/Optix/OptixImageTexture.cuh"
#include "flux/Optix/OptixImageTexturePool.h"
#include "flux/Optix/OptixTextureObject.h"
#include "flux/Scene/Context.h"
#include "flux/Shading/Texture.h"

#ifndef FLUX_TEST_FIXTURES_DIR
#error "FLUX_TEST_FIXTURES_DIR must name the FLux test fixtures directory"
#endif

namespace {
struct SampleImageTexture {
    flux::OptixImageTextureTable table;
    unsigned int textureIndex;
    flux::Vec2f const *uvs;
    flux::Vec4f *samples;
    flux::Vec2f duvdx;
    flux::Vec2f duvdy;
    bool point;

    KIRA_DEVICE void operator()(std::size_t index) const noexcept {
        auto const uv = make_float2(uvs[index].x(), uvs[index].y());
        auto const applied = point ? table.evalPoint4f(textureIndex, uv)
                                   : table.eval4f(
                                         textureIndex, uv, make_float2(duvdx.x(), duvdx.y()),
                                         make_float2(duvdy.x(), duvdy.y())
                                     );
        samples[index] = flux::Vec4f{applied.x, applied.y, applied.z, applied.w};
    }
};

class OptixImageTextureTests : public testing::Test {
protected:
    static void SetUpTestSuite() {
        if (!flux::test::hasCudaMemoryPoolSupport())
            GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";
    }

    [[nodiscard]] static std::filesystem::path path(std::string_view filename) {
        return std::filesystem::path{FLUX_TEST_OUTPUT_DIR} / filename;
    }

    void build(
        std::filesystem::path const &imagePath, std::string_view colorSpace = "linear",
        std::string_view filterMode = "point", std::string_view addressMode = "wrap",
        std::string_view componentMapping = {}
    ) {
        kira::Properties props;
        props.set("type", "image");
        props.set("path", flux::u8string(imagePath));
        props.set("color_space", std::string{colorSpace});
        props.set("filter_mode", std::string{filterMode});
        props.set("address_mode", std::string{addressMode});
        if (!componentMapping.empty())
            props.set("component_mapping", std::string{componentMapping});
        build(props);
    }

    void build(kira::Properties const &props) {
        (void)context->create<flux::Texture>(props);
        upload();
    }

    void build(flux::ImageTextureSpec const &spec) {
        (void)context->create<flux::ImageTexture>(spec);
        upload();
    }

    void upload() {
        texturePool.sync(*context);
        cudaStreamSynchronize(cudaStreamPerThread);
    }

    [[nodiscard]] std::vector<flux::Vec4f> sample(
        std::span<flux::Vec2f const> uvs, bool point = false, flux::Vec2f duvdx = {},
        flux::Vec2f duvdy = {}, unsigned int textureIndex = 0U
    ) const {
        flux::DeviceBuffer<flux::Vec2f> deviceUVs(
            cudaStreamPerThread, flux::test::getCurrentCudaMemoryPool()
        );
        flux::DeviceBuffer<flux::Vec4f> deviceSamples(
            cudaStreamPerThread, flux::test::getCurrentCudaMemoryPool()
        );
        deviceUVs.copyFromHostAndWait(uvs);
        deviceSamples.resize(uvs.size());
        flux::launchLinearKernel(
            uvs.size(),
            SampleImageTexture{
                .table = texturePool.getImpl(),
                .textureIndex = textureIndex,
                .uvs = deviceUVs.data(),
                .samples = deviceSamples.data(),
                .duvdx = duvdx,
                .duvdy = duvdy,
                .point = point,
            },
            cudaStreamPerThread
        );

        auto result = std::vector<flux::Vec4f>(uvs.size());
        deviceSamples.copyToHost(result);
        return result;
    }

    [[nodiscard]] flux::Vec4f sample(
        flux::Vec2f uv, bool point = false, flux::Vec2f duvdx = {}, flux::Vec2f duvdy = {},
        unsigned int textureIndex = 0U
    ) const {
        auto const uvs = std::array{uv};
        return sample(uvs, point, duvdx, duvdy, textureIndex).front();
    }

    flux::Ref<flux::Context> context = flux::Context::create();
    flux::DeletionQueue deletionQueue{cudaStreamPerThread};
    flux::OptixImageTexturePool texturePool{deletionQueue, flux::test::getCurrentCudaMemoryPool()};
};

struct ImageStorageCase {
    char const *name;
    flux::ImageComponentType componentType;
    std::uint8_t componentCount;
    char const *extension;
    float tolerance;
};

class OptixImageStorageTests : public OptixImageTextureTests,
                               public testing::WithParamInterface<ImageStorageCase> {};

class OptixSRGBStorageTests : public OptixImageTextureTests,
                              public testing::WithParamInterface<ImageStorageCase> {};

struct ImageOrientationCase {
    char const *name;
    int orientation;
    flux::Vec2u extent;
    std::array<float, 6> bottomUp;
};

/// A texture whose address mode is border, except on the axis that \c property sets to clamp.
struct AxisAddressModeCase {
    char const *property;
    flux::Vec2f outsideOnClampedAxis;
    flux::Vec2f outsideOnOtherAxis;
};

class OptixAxisAddressModeTests : public OptixImageTextureTests,
                                  public testing::WithParamInterface<AxisAddressModeCase> {};

class OptixImageOrientationTests : public OptixImageTextureTests,
                                   public testing::WithParamInterface<ImageOrientationCase> {};
} // namespace

TEST_P(OptixImageStorageTests, SamplesStoredComponents) {
    auto const &parameter = GetParam();
    auto const componentNames = std::array<std::string_view, 4>{"R", "G", "B", "A"};
    auto const pixels = std::array{0.25F, 0.5F, 0.75F, 1.0F};
    auto const imagePath = path(std::string{parameter.name} + parameter.extension);
    flux::test::writeFloatImage(
        imagePath, {pixels.data(), parameter.componentCount}, {1, 1},
        {componentNames.data(), parameter.componentCount}, parameter.componentType
    );
    build(imagePath);

    auto const &asset = context->getObjects<flux::ImageTexture>().front()->getImageAsset();
    ASSERT_EQ(asset->getComponentType(), parameter.componentType);
    ASSERT_EQ(asset->getComponentCount(), parameter.componentCount);

    auto expected = flux::Vec4f{pixels[0], pixels[0], pixels[0], 1.0F};
    if (parameter.componentCount == 2)
        expected = flux::Vec4f{pixels[0], pixels[0], pixels[0], pixels[1]};
    else if (parameter.componentCount == 4)
        expected = flux::Vec4f{pixels[0], pixels[1], pixels[2], pixels[3]};

    for (auto const point : {false, true}) {
        SCOPED_TRACE(point ? "point" : "filtered");
        auto const value = sample({0.5F, 0.5F}, point);
        EXPECT_NEAR(value.x(), expected.x(), parameter.tolerance);
        EXPECT_NEAR(value.y(), expected.y(), parameter.tolerance);
        EXPECT_NEAR(value.z(), expected.z(), parameter.tolerance);
        EXPECT_NEAR(value.w(), expected.w(), parameter.tolerance);
    }
}

INSTANTIATE_TEST_SUITE_P(
    ComponentLayouts, OptixImageStorageTests,
    testing::Values(
        ImageStorageCase{"UNorm8_1", flux::ImageComponentType::UNorm8, 1, ".tif", 2.0e-3F},
        ImageStorageCase{"UNorm8_2", flux::ImageComponentType::UNorm8, 2, ".tif", 2.0e-3F},
        ImageStorageCase{"UNorm8_4", flux::ImageComponentType::UNorm8, 4, ".tif", 2.0e-3F},
        ImageStorageCase{"Float16_1", flux::ImageComponentType::Float16, 1, ".exr", 1.0e-3F},
        ImageStorageCase{"Float16_2", flux::ImageComponentType::Float16, 2, ".exr", 1.0e-3F},
        ImageStorageCase{"Float16_4", flux::ImageComponentType::Float16, 4, ".exr", 1.0e-3F},
        ImageStorageCase{"Float32_1", flux::ImageComponentType::Float32, 1, ".exr", 1.0e-6F},
        ImageStorageCase{"Float32_2", flux::ImageComponentType::Float32, 2, ".exr", 1.0e-6F},
        ImageStorageCase{"Float32_4", flux::ImageComponentType::Float32, 4, ".exr", 1.0e-6F}
    ),
    [](testing::TestParamInfo<ImageStorageCase> const &info) { return info.param.name; }
);

TEST_P(OptixImageOrientationTests, AppliesImageOrientation) {
    auto const &parameter = GetParam();
    auto const imagePath = path(std::string{parameter.name} + ".exr");
    auto const componentNames = std::array<std::string_view, 1>{"Y"};
    auto const pixels = std::array{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    flux::test::writeFloatImage(
        imagePath, pixels, {3, 2}, componentNames, flux::ImageComponentType::Float32,
        parameter.orientation
    );
    build(imagePath);

    EXPECT_EQ(
        context->getObjects<flux::ImageTexture>().front()->getImageAsset()->getExtent(),
        parameter.extent
    );
    for (auto y = std::uint32_t{}; y < parameter.extent.y(); ++y) {
        for (auto x = std::uint32_t{}; x < parameter.extent.x(); ++x) {
            SCOPED_TRACE(testing::Message{} << "pixel = (" << x << ", " << y << ')');
            auto const uv = flux::Vec2f{
                (static_cast<float>(x) + 0.5F) / static_cast<float>(parameter.extent.x()),
                (static_cast<float>(y) + 0.5F) / static_cast<float>(parameter.extent.y()),
            };
            EXPECT_FLOAT_EQ(sample(uv).x(), parameter.bottomUp[y * parameter.extent.x() + x]);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Orientations, OptixImageOrientationTests,
    testing::Values(
        ImageOrientationCase{"Identity", 1, {3, 2}, {4, 5, 6, 1, 2, 3}},
        ImageOrientationCase{"MirrorVertical", 4, {3, 2}, {1, 2, 3, 4, 5, 6}},
        ImageOrientationCase{"Transpose", 5, {2, 3}, {3, 6, 2, 5, 1, 4}},
        ImageOrientationCase{"Transverse", 7, {2, 3}, {4, 1, 5, 2, 6, 3}},
        ImageOrientationCase{"Rotate270", 8, {2, 3}, {1, 4, 2, 5, 3, 6}}
    ),
    [](testing::TestParamInfo<ImageOrientationCase> const &info) { return info.param.name; }
);

TEST_F(OptixImageTextureTests, FiltersLinearSRGBValues) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "SRGBFilter2x2.ppm", "srgb", "linear");

    auto const value = sample({0.5F, 0.5F});
    EXPECT_NEAR(value.x(), 0.28918776F, 2.0e-4F);
    EXPECT_NEAR(value.y(), 0.28918776F, 2.0e-4F);
    EXPECT_NEAR(value.z(), 0.28918776F, 2.0e-4F);
    EXPECT_FLOAT_EQ(value.w(), 1.0F);
}

TEST_F(OptixImageTextureTests, FiltersMipLevels) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "linear", "linear");

    auto const value = sample({0.1F, 0.1F}, false, {1.0F, 0.0F}, {0.0F, 1.0F});
    constexpr auto expected = 128.0F / 255.0F;
    EXPECT_NEAR(value.x(), expected, 1.0e-5F);
    EXPECT_NEAR(value.y(), expected, 1.0e-5F);
    EXPECT_NEAR(value.z(), expected, 1.0e-5F);
}

TEST_F(OptixImageTextureTests, ReadsTheMipLevelsOfTheFile) {
    // Level 1 is black, where a resample of the white level 0 would be white.
    build(
        std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Shared/Textures/WhiteWithBlackMip.exr",
        "linear", "linear"
    );

    auto const value = sample({0.5F, 0.5F}, false, {1.0F, 0.0F}, {0.0F, 1.0F});
    EXPECT_FLOAT_EQ(value.x(), 0.0F);
    EXPECT_FLOAT_EQ(value.y(), 0.0F);
    EXPECT_FLOAT_EQ(value.z(), 0.0F);
}

TEST_F(OptixImageTextureTests, FiltersOddSizedMipLevels) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture3x3.ppm", "linear", "linear");

    auto const value = sample({0.5F, 0.5F}, false, {1.0F, 0.0F}, {0.0F, 1.0F});
    EXPECT_FLOAT_EQ(value.x(), 1.0F);
    EXPECT_FLOAT_EQ(value.y(), 1.0F);
    EXPECT_FLOAT_EQ(value.z(), 1.0F);
}

TEST_F(OptixImageTextureTests, BuildsSRGBMipLevelsInLinearSpace) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "SRGBFilter2x2.ppm", "srgb", "linear");

    auto const value = sample({0.1F, 0.1F}, false, {1.0F, 0.0F}, {0.0F, 1.0F});
    EXPECT_NEAR(value.x(), 0.28918776F, 2.5e-3F);
    EXPECT_NEAR(value.y(), 0.28918776F, 2.5e-3F);
    EXPECT_NEAR(value.z(), 0.28918776F, 2.5e-3F);
}

TEST_F(OptixImageTextureTests, KeepsPointFilteredView) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "srgb", "linear");

    EXPECT_EQ(sample({0.49F, 0.25F}, true), (flux::Vec4f{0.0F, 0.0F, 1.0F, 1.0F}));
}

TEST_F(OptixImageTextureTests, MoveKeepsTheHandleAndEmptiesTheSource) {
    kira::Properties props;
    props.set("type", "image");
    props.set(
        "path", flux::u8string(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm")
    );
    (void)context->create<flux::Texture>(props);
    auto const texture = context->getObjects<flux::ImageTexture>().front();

    flux::OptixImagePool imagePool{deletionQueue};
    auto const assets = std::array{texture->getImageAsset()};
    imagePool.add(assets);
    auto const image = imagePool.getImpl(texture->getImageAsset()->getId());
    auto filtered =
        flux::createTextureObject(image, texture->getAddressModes(), texture->getFilterMode());
    auto point = flux::createTextureObject(
        image, texture->getAddressModes(), flux::ImageTextureFilterMode::Point
    );
    auto const handle = filtered.get();
    ASSERT_NE(handle, cudaTextureObject_t{});
    ASSERT_NE(point.get(), cudaTextureObject_t{});

    flux::CudaTextureObject moved(std::move(filtered));
    EXPECT_EQ(moved.get(), handle);
    EXPECT_EQ(filtered.get(), cudaTextureObject_t{});

    point = std::move(moved);
    EXPECT_EQ(point.get(), handle);
    EXPECT_EQ(moved.get(), cudaTextureObject_t{});
}

TEST_F(OptixImageTextureTests, WrapsCoordinates) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "srgb");

    EXPECT_EQ(sample({1.25F, 0.25F}), sample({0.25F, 0.25F}));
}

TEST_P(OptixAxisAddressModeTests, AppliesAddressModeToEachAxis) {
    auto const &parameter = GetParam();
    kira::Properties props;
    props.set("type", "image");
    props.set(
        "path", flux::u8string(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm")
    );
    props.set("filter_mode", std::string{"point"});
    props.set("address_mode", std::string{"border"});
    props.set(parameter.property, std::string{"clamp"});
    build(props);

    auto const inside = sample({0.25F, 0.25F});
    EXPECT_NE(inside, flux::Vec4f{});
    EXPECT_EQ(sample(parameter.outsideOnClampedAxis), inside);
    EXPECT_EQ(sample(parameter.outsideOnOtherAxis), flux::Vec4f{});
}

INSTANTIATE_TEST_SUITE_P(
    Axes, OptixAxisAddressModeTests,
    testing::Values(
        AxisAddressModeCase{"address_mode_u", {-0.25F, 0.25F}, {0.25F, -0.25F}},
        AxisAddressModeCase{"address_mode_v", {0.25F, -0.25F}, {-0.25F, 0.25F}}
    ),
    [](testing::TestParamInfo<AxisAddressModeCase> const &info) { return info.param.property; }
);

TEST_F(OptixImageTextureTests, FiltersAcrossBorder) {
    build(
        std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "linear", "linear",
        "border"
    );

    EXPECT_EQ(sample({-0.25F, 0.25F}), flux::Vec4f{});
    auto const edge = sample({0.0F, 0.25F});
    EXPECT_FLOAT_EQ(edge.x(), 0.0F);
    EXPECT_FLOAT_EQ(edge.y(), 0.0F);
    EXPECT_NEAR(edge.z(), 0.5F, 1.0e-4F);
    EXPECT_NEAR(edge.w(), 0.5F, 1.0e-4F);
}

TEST_F(OptixImageTextureTests, AppliesComponentMappingAfterBorderFiltering) {
    build(
        std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "linear", "linear",
        "border", "1x0w"
    );

    EXPECT_EQ(sample({-0.25F, 0.25F}), (flux::Vec4f{1.0F, 0.0F, 0.0F, 0.0F}));
    auto const edge = sample({0.0F, 0.25F});
    EXPECT_FLOAT_EQ(edge.x(), 1.0F);
    EXPECT_FLOAT_EQ(edge.y(), 0.0F);
    EXPECT_FLOAT_EQ(edge.z(), 0.0F);
    EXPECT_NEAR(edge.w(), 0.5F, 1.0e-4F);
}

TEST_F(OptixImageTextureTests, AppliesScaleAndBiasAfterComponentMapping) {
    auto const imagePath = path("optix-scale-bias.exr");
    auto const componentNames = std::array<std::string_view, 4>{"R", "G", "B", "A"};
    auto const pixels = std::array{0.25F, 0.5F, 0.75F, 1.0F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1}, componentNames);
    kira::Properties props;
    props.set("type", "image");
    props.set("path", flux::u8string(imagePath));
    props.set("filter_mode", std::string{"point"});
    props.set("component_mapping", std::string{"zyx1"});
    props.set("scale", flux::Vec4f{2.0F, 4.0F, 8.0F, 0.5F});
    props.set("bias", flux::Vec4f{1.0F, 0.0F, -1.0F, 0.25F});
    build(props);

    EXPECT_EQ(sample({0.5F, 0.5F}), (flux::Vec4f{2.5F, 2.0F, 1.0F, 0.75F}));
}

TEST_F(OptixImageTextureTests, MissingFileSamplesAsZero) {
    build(path("optix-missing-file.exr"));

    EXPECT_EQ(sample({0.5F, 0.5F}), flux::Vec4f{});
}

TEST_F(OptixImageTextureTests, EmptyPathSamplesAsZero) {
    build("");

    EXPECT_EQ(sample({0.5F, 0.5F}), flux::Vec4f{});
}

TEST_F(OptixImageTextureTests, ConvertsTheColorSpaceOfTheFileToLinearRec709) {
    auto const imagePath = path("optix-acescg.exr");
    auto const pixels = std::array{0.5F, 0.25F, 0.125F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1});
    build(
        flux::ImageTextureSpec{
            .image = {
                .resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)},
                .colorSpace = "acescg"
            }
        }
    );

    // The ACEScg to Rec.709 matrix applied to the texel.
    auto const value = sample({0.5F, 0.5F}, true);
    EXPECT_NEAR(value.x(), 0.68667F, 3.0e-5F);
    EXPECT_NEAR(value.y(), 0.21875F, 3.0e-5F);
    EXPECT_NEAR(value.z(), 0.09988F, 3.0e-5F);
    EXPECT_FLOAT_EQ(value.w(), 1.0F);
}

TEST_F(OptixImageTextureTests, DecodesUNorm8SRGB) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "SRGB.ppm", "srgb");

    auto const value = sample({0.5F, 0.5F});
    EXPECT_NEAR(value.x(), 0.03310477F, 2.5e-4F);
    EXPECT_NEAR(value.y(), 0.13286832F, 2.5e-4F);
    EXPECT_NEAR(value.z(), 0.31854678F, 2.5e-4F);
    EXPECT_FLOAT_EQ(value.w(), 1.0F);
}

TEST_F(OptixImageTextureTests, DecodesFiltersAndBuildsMipsForSingleChannelUNorm8SRGB) {
    auto const imagePath = path("optix-gray-srgb-2x2.tif");
    auto const componentNames = std::array<std::string_view, 1>{"Y"};
    auto const pixels = std::array{0.0F, 0.0F, 128.0F / 255.0F, 1.0F};
    flux::test::writeFloatImage(
        imagePath, pixels, {2, 2}, componentNames, flux::ImageComponentType::UNorm8
    );
    build(imagePath, "srgb", "linear");

    auto const &asset = context->getObjects<flux::ImageTexture>().front()->getImageAsset();
    EXPECT_EQ(asset->getComponentCount(), 1);
    EXPECT_EQ(asset->getComponentType(), flux::ImageComponentType::UNorm8);

    constexpr auto linearMidGray = 0.2158605F;
    auto const pointValue = sample({0.25F, 0.25F}, true);
    EXPECT_NEAR(pointValue.x(), linearMidGray, 2.5e-4F);
    EXPECT_FLOAT_EQ(pointValue.y(), pointValue.x());
    EXPECT_FLOAT_EQ(pointValue.z(), pointValue.x());
    EXPECT_FLOAT_EQ(pointValue.w(), 1.0F);

    constexpr auto expectedMean = (linearMidGray + 1.0F) * 0.25F;
    auto const filteredValue = sample({0.5F, 0.5F});
    EXPECT_NEAR(filteredValue.x(), expectedMean, 2.0e-3F);

    auto const mipValue = sample({0.1F, 0.1F}, false, {1.0F, 0.0F}, {0.0F, 1.0F});
    EXPECT_NEAR(mipValue.x(), expectedMean, 3.0e-3F);
}

TEST_F(OptixImageTextureTests, ConvertsSingleChannelUNorm8NonSRGBColorSpace) {
    auto const imagePath = path("optix-gray-g22-unorm8.tif");
    auto const componentNames = std::array<std::string_view, 1>{"Y"};
    auto const pixels = std::array{128.0F / 255.0F};
    flux::test::writeFloatImage(
        imagePath, pixels, {1, 1}, componentNames, flux::ImageComponentType::UNorm8
    );
    build(
        flux::ImageTextureSpec{
            .image = {
                .resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)},
                .colorSpace = "g22_rec709",
            }
        }
    );

    auto const &asset = context->getObjects<flux::ImageTexture>().front()->getImageAsset();
    EXPECT_EQ(asset->getComponentType(), flux::ImageComponentType::Float16);

    // (128 / 255)^2.2 = 0.2195197...
    auto const value = sample({0.5F, 0.5F}, true);
    EXPECT_NEAR(value.x(), 0.2195197F, 1.0e-3F);
    EXPECT_FLOAT_EQ(value.y(), value.x());
    EXPECT_FLOAT_EQ(value.z(), value.x());
    EXPECT_FLOAT_EQ(value.w(), 1.0F);
}

TEST_F(OptixImageTextureTests, KeepsTheRangeOfAnUNorm8ImageThatItConverts) {
    auto const imagePath = path("optix-acescg-unorm8.tif");
    auto const pixels = std::array{1.0F, 0.0F, 0.0F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1}, {}, flux::ImageComponentType::UNorm8);
    build(
        flux::ImageTextureSpec{
            .image = {
                .resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)},
                .colorSpace = "acescg"
            }
        }
    );

    // The first column of the ACEScg to Rec.709 matrix leaves [0, 1].
    auto const value = sample({0.5F, 0.5F}, true);
    EXPECT_NEAR(value.x(), 1.70505F, 2.0e-3F);
    EXPECT_NEAR(value.y(), -0.13026F, 2.0e-3F);
    EXPECT_NEAR(value.z(), -0.02400F, 2.0e-3F);
}

TEST_F(OptixImageTextureTests, PreservesStraightAlphaDuringSRGBConversion) {
    auto const imagePath = path("optix-straight-alpha.tif");
    auto const componentNames = std::array<std::string_view, 4>{"R", "G", "B", "A"};
    auto const pixels = std::array{1.0F, 0.5F, 0.25F, 0.5F};
    flux::test::writeFloatImage(
        imagePath, pixels, {1, 1}, componentNames, flux::ImageComponentType::UNorm8
    );
    build(imagePath, "srgb");

    auto const value = sample({0.5F, 0.5F});
    EXPECT_NEAR(value.x(), 1.0F, 2.0e-3F);
    EXPECT_NEAR(value.y(), 0.21404114F, 2.0e-3F);
    EXPECT_NEAR(value.z(), 0.05087609F, 2.0e-3F);
    EXPECT_NEAR(value.w(), 128.0F / 255.0F, 2.0e-3F);
}

TEST_P(OptixSRGBStorageTests, ConvertsComponentsBeforeUpload) {
    auto const &parameter = GetParam();
    auto const imagePath = path(std::string{parameter.name} + parameter.extension);
    auto const componentNames = std::array<std::string_view, 4>{"R", "G", "B", "A"};
    auto const pixels = std::array{0.5F, 0.25F, 0.75F, 0.4F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1}, componentNames, parameter.componentType);
    build(imagePath, "srgb");

    EXPECT_EQ(
        context->getObjects<flux::ImageTexture>().front()->getImageAsset()->getComponentType(),
        parameter.componentType
    );
    auto const value = sample({0.5F, 0.5F});
    EXPECT_NEAR(value.x(), 0.21404114F, parameter.tolerance);
    EXPECT_NEAR(value.y(), 0.05087609F, parameter.tolerance);
    EXPECT_NEAR(value.z(), 0.52252155F, parameter.tolerance);
    EXPECT_NEAR(value.w(), 0.4F, parameter.tolerance);
}

INSTANTIATE_TEST_SUITE_P(
    FloatingPointStorage, OptixSRGBStorageTests,
    testing::Values(
        ImageStorageCase{"Float16SRGB", flux::ImageComponentType::Float16, 4, ".exr", 1.0e-3F},
        ImageStorageCase{"Float32SRGB", flux::ImageComponentType::Float32, 4, ".exr", 2.0e-5F}
    ),
    [](testing::TestParamInfo<ImageStorageCase> const &info) { return info.param.name; }
);

namespace {
[[nodiscard]] flux::Ref<flux::ImageAsset const>
createAsset(flux::Context &context, std::string_view filename) {
    kira::Properties props;
    props.set("type", "image");
    props.set("path", flux::u8string(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / filename));
    (void)context.create<flux::Texture>(props);
    auto const textures = context.getObjects<flux::ImageTexture>();
    return textures.back()->getImageAsset();
}
} // namespace

TEST(OptixImagePoolTests, AddsAndRemovesImagesInBatches) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    auto const assets = std::array{
        createAsset(*context, "Texture2x2.ppm"),
        createAsset(*context, "Texture3x3.ppm"),
    };
    auto const kept = assets[0]->getId();
    auto const dropped = assets[1]->getId();

    flux::DeletionQueue deletionQueue{cudaStreamPerThread};
    flux::OptixImagePool pool{deletionQueue};
    pool.add(assets);
    EXPECT_EQ(pool.getIds().size(), 2U);

    // The second ID is absent once the first removes the image.
    auto const removed = std::array{dropped, dropped};
    pool.remove(removed);
    EXPECT_TRUE(pool.contains(kept));
    EXPECT_FALSE(pool.contains(dropped));
    EXPECT_THROW((void)pool.getImpl(dropped), std::out_of_range);
}

TEST_F(OptixImageTextureTests, AnImageWithAnUnreadableMipLevelSamplesAsZero) {
    auto const unreadablePath = path("optix-unreadable-mip-level.exr");
    flux::test::writeImageWithUnreadableMipLevel(unreadablePath);
    auto const goodPath = path("optix-good-image.exr");
    auto const pixels = std::array{0.25F, 0.5F, 0.75F};
    flux::test::writeFloatImage(goodPath, pixels, {1, 1});
    auto const unreadable = context->create<flux::ImageTexture>(flux::ImageTextureSpec{
        .image = {.resolvedPath = flux::ResolvedPath{flux::u8string(unreadablePath)}}
    });
    auto const good = context->create<flux::ImageTexture>(flux::ImageTextureSpec{
        .image = {.resolvedPath = flux::ResolvedPath{flux::u8string(goodPath)}}
    });

    EXPECT_NO_THROW(upload());
    auto const unreadableIndex = context->getIndex<flux::ImageTexture>(unreadable->getContextId());
    auto const goodIndex = context->getIndex<flux::ImageTexture>(good->getContextId());
    EXPECT_EQ(
        sample({0.5F, 0.5F}, true, {}, {}, unreadableIndex), (flux::Vec4f{0.0F, 0.0F, 0.0F, 0.0F})
    );
    EXPECT_EQ(
        sample({0.5F, 0.5F}, true, {}, {}, goodIndex), (flux::Vec4f{0.25F, 0.5F, 0.75F, 1.0F})
    );
}

TEST_F(OptixImageTextureTests, SamplesANameThatIsNotAFileAsTheSameImageReadFromAFile) {
    auto const imagePath = path("optix-memory-sampled.exr");
    auto const pixels = std::array{0.25F, 0.75F};
    flux::test::writeFloatImage(imagePath, pixels, {2, 1});
    auto const uvs = std::array{flux::Vec2f{0.25F, 0.5F}, flux::Vec2f{0.75F, 0.5F}};
    auto fileSystem = std::make_unique<flux::test::InMemoryFileSystem>();
    fileSystem->addFile(flux::ResolvedPath{"memory/a.exr"}, imagePath);
    context = flux::Context::create(std::move(fileSystem));
    kira::Properties served;
    served.set("type", "image");
    served.set("path", "memory/a.exr");
    served.set("filter_mode", "point");
    build(served);
    auto const fromMemory = sample(uvs, /* point = */ true);

    context = flux::Context::create();
    build(imagePath);
    auto const fromFile = sample(uvs, /* point = */ true);

    EXPECT_EQ(fromMemory, fromFile);
    EXPECT_EQ(fromMemory[1], (flux::Vec4f{0.75F, 0.75F, 0.75F, 1.0F}));
}

TEST_F(OptixImageTextureTests, SamplesAsZeroAFileWhoseReadStopsInItsPixels) {
    auto const imagePath = path("optix-memory-short-pixels.exr");
    auto const pixels = std::array{0.25F, 0.5F, 0.75F, 0.75F, 0.5F, 0.25F};
    flux::test::writeFloatImage(imagePath, pixels, {2, 1});
    auto fileSystem = std::make_unique<flux::test::InMemoryFileSystem>();
    fileSystem->addFile(
        flux::ResolvedPath{"memory/a.exr"}, imagePath, std::filesystem::file_size(imagePath) - 1
    );
    context = flux::Context::create(std::move(fileSystem));
    kira::Properties served;
    served.set("type", "image");
    served.set("path", "memory/a.exr");
    served.set("filter_mode", "point");
    build(served);

    EXPECT_EQ(sample({0.25F, 0.5F}, /* point = */ true), flux::Vec4f{});
    EXPECT_EQ(sample({0.75F, 0.5F}, /* point = */ true), flux::Vec4f{});
}

TEST_F(OptixImageTextureTests, SamplesSparseUdimTiles) {
    auto const dir = path("optix-udim-sparse");
    std::filesystem::create_directories(dir);
    auto const rgb = std::array<std::string_view, 3>{"R", "G", "B"};
    auto const gray = std::array<std::string_view, 1>{"Y"};
    flux::test::writeFloatImage(dir / "m.1001.exr", std::array{0.25F, 0.5F, 0.75F}, {1, 1}, rgb);
    flux::test::writeFloatImage(
        dir / "m.1012.exr", std::array{0.25F, 0.5F, 0.75F, 1.0F}, {2, 2}, gray,
        flux::ImageComponentType::Float32, 6
    );
    build(dir / "m.<UDIM>.exr", "linear", "point");

    EXPECT_EQ(sample({0.5F, 0.5F}, false), (flux::Vec4f{0.25F, 0.5F, 0.75F, 1.0F}));
    EXPECT_EQ(sample({1.5F, 0.5F}, false), flux::Vec4f{});
    for (auto const point : {false, true}) {
        SCOPED_TRACE(point ? "point" : "filtered");
        EXPECT_EQ(sample({1.25F, 1.25F}, point), (flux::Vec4f{1.0F, 1.0F, 1.0F, 1.0F}));
    }
}

TEST_F(OptixImageTextureTests, RejectsOutOfBoundsUdimCoordinates) {
    auto const dir = path("optix-udim-oob");
    std::filesystem::create_directories(dir);
    auto const rgb = std::array<std::string_view, 3>{"R", "G", "B"};
    // Tile 1011 (slot 10) catches missing column checks at u = 10.1, and tile 1065 (slot 64)
    // catches missing row checks when 429496736 * 10 wraps mod 2^32 to 64.
    flux::test::writeFloatImage(dir / "tile.1001.exr", std::array{1.0F, 0.0F, 0.0F}, {1, 1}, rgb);
    flux::test::writeFloatImage(dir / "tile.1011.exr", std::array{0.0F, 1.0F, 0.0F}, {1, 1}, rgb);
    flux::test::writeFloatImage(dir / "tile.1065.exr", std::array{0.0F, 0.0F, 1.0F}, {1, 1}, rgb);
    build(dir / "tile.<UDIM>.exr", "linear", "point");

    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(sample({0.5F, 0.5F}, false), (flux::Vec4f{1.0F, 0.0F, 0.0F, 1.0F}));
    EXPECT_EQ(sample({1.5F, 0.5F}, false), flux::Vec4f{});
    EXPECT_EQ(sample({-0.1F, 0.5F}, false), flux::Vec4f{});
    EXPECT_EQ(sample({10.1F, 0.5F}, false), flux::Vec4f{});
    EXPECT_EQ(sample({0.5F, -0.1F}, false), flux::Vec4f{});
    EXPECT_EQ(sample({0.5F, 900.5F}, false), flux::Vec4f{});
    EXPECT_EQ(sample({0.5F, 429496736.5F}, false), flux::Vec4f{});
    EXPECT_EQ(sample({nan, 0.5F}, false), flux::Vec4f{});
    EXPECT_EQ(sample({0.5F, nan}, false), flux::Vec4f{});
    EXPECT_EQ(sample({inf, 0.5F}, false), flux::Vec4f{});
    EXPECT_EQ(sample({-inf, 0.5F}, false), flux::Vec4f{});
}

#include <OpenImageIO/imagebuf.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>

#include "ImageWithUnreadableMipLevel.h"
#include "InMemoryFileSystem.h"
#include "TestUtils.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Embree/EmbreeImageTexturePool.h"
#include "flux/Scene/Context.h"
#include "flux/Shading/Texture.h"

#ifndef FLUX_TEST_FIXTURES_DIR
#error "FLUX_TEST_FIXTURES_DIR must name the FLux test fixtures directory"
#endif

namespace {
/// OIIO reads \c $OCIO when it first needs its default config, so this runs before any test.
class OcioEnvironment : public testing::Environment {
public:
    void SetUp() override {
#ifdef _WIN32
        _putenv_s("OCIO", "ocio://default");
#else
        setenv("OCIO", "ocio://default", /* overwrite = */ 1);
#endif
    }
};

[[maybe_unused]] auto *const ocioEnvironment =
    testing::AddGlobalTestEnvironment(new OcioEnvironment);

class EmbreeImageTextureTests : public testing::Test {
protected:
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
        pool.build(*context);
    }

    [[nodiscard]] flux::Vec4f
    sample(flux::Vec2f uv, flux::Vec2f duvdx = {}, flux::Vec2f duvdy = {}) const noexcept {
        return pool.getImpl().eval4f(0, uv, duvdx, duvdy);
    }

    static void expectNear(flux::Vec4f const &actual, flux::Vec4f const &expected) {
        constexpr auto tolerance = 3.0e-5F;
        EXPECT_NEAR(actual.x(), expected.x(), tolerance);
        EXPECT_NEAR(actual.y(), expected.y(), tolerance);
        EXPECT_NEAR(actual.z(), expected.z(), tolerance);
        EXPECT_NEAR(actual.w(), expected.w(), tolerance);
    }

    flux::Ref<flux::Context> context = flux::Context::create();
    flux::EmbreeImageTexturePool pool;
};

struct ImageOrientationCase {
    char const *name;
    int orientation;
    flux::Vec2u extent;
    std::array<float, 6> bottomUp;
};

struct BadAssetCase {
    char const *name;
    char const *colorSpace;
    void (*write)(std::filesystem::path const &);
};

void writeTwoChannelImage(std::filesystem::path const &imagePath) {
    auto const pixels = std::array{0.25F, 0.75F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1});
}

void writeSinglePixel(std::filesystem::path const &imagePath, OIIO::ImageSpec const &spec) {
    auto const pixels = std::array{0.5F};
    auto const bytes = std::as_bytes(std::span{pixels});
    auto image = OIIO::ImageBuf{spec, OIIO::cspan<std::byte>{bytes.data(), bytes.size()}};
    ASSERT_TRUE(image.write(imagePath.string())) << image.geterror();
}

void writeOffsetDataWindow(std::filesystem::path const &imagePath) {
    auto spec = OIIO::ImageSpec{1, 1, 1, OIIO::TypeDesc::FLOAT};
    spec.x = 1;
    spec.full_x = 1;
    writeSinglePixel(imagePath, spec);
}

void writeInvalidOrientation(std::filesystem::path const &imagePath) {
    auto spec = OIIO::ImageSpec{1, 1, 1, OIIO::TypeDesc::FLOAT};
    spec.attribute("Orientation", 9);
    writeSinglePixel(imagePath, spec);
}

/// A texture whose address mode is border, except on the axis that \c property sets to clamp.
struct AxisAddressModeCase {
    char const *property;
    flux::Vec2f outsideOnClampedAxis;
    flux::Vec2f outsideOnOtherAxis;
};

class EmbreeAxisAddressModeTests : public EmbreeImageTextureTests,
                                   public testing::WithParamInterface<AxisAddressModeCase> {};

class EmbreeBadAssetTests : public EmbreeImageTextureTests,
                            public testing::WithParamInterface<BadAssetCase> {};

class EmbreeImageOrientationTests : public EmbreeImageTextureTests,
                                    public testing::WithParamInterface<ImageOrientationCase> {};
} // namespace

TEST_F(EmbreeImageTextureTests, PreservesStraightAlphaDuringSRGBConversion) {
    auto const imagePath = path("straight-alpha.tif");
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

TEST_P(EmbreeBadAssetTests, BadAssetSamplesAsZero) {
    auto const &parameter = GetParam();
    auto const imagePath = path(std::string{parameter.name} + ".exr");
    if (parameter.write)
        parameter.write(imagePath);
    build(imagePath, parameter.colorSpace);

    EXPECT_EQ(sample({0.5F, 0.5F}), flux::Vec4f{});
}

INSTANTIATE_TEST_SUITE_P(
    Defects, EmbreeBadAssetTests,
    testing::Values(
        BadAssetCase{"MissingFile", "linear", nullptr},
        BadAssetCase{"MissingFileAuto", "auto", nullptr},
        BadAssetCase{"TwoChannelSRGB", "srgb", writeTwoChannelImage},
        BadAssetCase{"OffsetDataWindow", "linear", writeOffsetDataWindow},
        BadAssetCase{"BadOrientation", "linear", writeInvalidOrientation}
    ),
    [](testing::TestParamInfo<BadAssetCase> const &info) { return info.param.name; }
);

TEST_P(EmbreeImageOrientationTests, AppliesImageOrientation) {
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
    Orientations, EmbreeImageOrientationTests,
    testing::Values(
        ImageOrientationCase{"Identity", 1, {3, 2}, {4, 5, 6, 1, 2, 3}},
        ImageOrientationCase{"MirrorHorizontal", 2, {3, 2}, {6, 5, 4, 3, 2, 1}},
        ImageOrientationCase{"Rotate180", 3, {3, 2}, {3, 2, 1, 6, 5, 4}},
        ImageOrientationCase{"MirrorVertical", 4, {3, 2}, {1, 2, 3, 4, 5, 6}},
        ImageOrientationCase{"Transpose", 5, {2, 3}, {3, 6, 2, 5, 1, 4}},
        ImageOrientationCase{"Rotate90", 6, {2, 3}, {6, 3, 5, 2, 4, 1}},
        ImageOrientationCase{"Transverse", 7, {2, 3}, {4, 1, 5, 2, 6, 3}},
        ImageOrientationCase{"Rotate270", 8, {2, 3}, {1, 4, 2, 5, 3, 6}}
    ),
    [](testing::TestParamInfo<ImageOrientationCase> const &info) { return info.param.name; }
);

TEST_F(EmbreeImageTextureTests, AutoColorSpaceSharesTheAssetOfTheColorSpaceItChooses) {
    auto const fixtures = std::filesystem::path{FLUX_TEST_FIXTURES_DIR};
    auto const create = [&](std::filesystem::path const &imagePath, std::string const &colorSpace) {
        kira::Properties props;
        props.set("type", "image");
        props.set("path", flux::u8string(imagePath));
        props.set("color_space", colorSpace);
        (void)context->create<flux::Texture>(props);
        return context->getObjects<flux::ImageTexture>().back()->getImageAsset();
    };

    EXPECT_EQ(create(fixtures / "SRGB.ppm", "auto"), create(fixtures / "SRGB.ppm", "srgb"));
    EXPECT_EQ(create(fixtures / "Gray2x2.pgm", "auto"), create(fixtures / "Gray2x2.pgm", "linear"));
}

TEST_F(EmbreeImageTextureTests, EvaluatesPointSamplesOfALinearlyFilteredTexture) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "srgb", "linear");

    expectNear(pool.getImpl().evalPoint4f(0, {0.49F, 0.25F}), {0.0F, 0.0F, 1.0F, 1.0F});
}

TEST_F(EmbreeImageTextureTests, FiltersLinearSRGBValues) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "SRGBFilter2x2.ppm", "srgb", "linear");

    auto const value = sample({0.5F, 0.5F});
    EXPECT_NEAR(value.x(), 0.28918776F, 1.5e-3F);
    EXPECT_NEAR(value.y(), 0.28918776F, 1.5e-3F);
    EXPECT_NEAR(value.z(), 0.28918776F, 1.5e-3F);
    EXPECT_FLOAT_EQ(value.w(), 1.0F);
}

TEST_F(EmbreeImageTextureTests, FiltersMipLevels) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "linear", "linear");

    constexpr auto expected = 128.0F / 255.0F;
    expectNear(
        sample({0.1F, 0.1F}, {1.0F, 0.0F}, {0.0F, 1.0F}), {expected, expected, expected, 1.0F}
    );
}

TEST_F(EmbreeImageTextureTests, BuildsSRGBMipLevelsInLinearSpace) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "SRGBFilter2x2.ppm", "srgb", "linear");

    auto const value = sample({0.1F, 0.1F}, {1.0F, 0.0F}, {0.0F, 1.0F});
    EXPECT_NEAR(value.x(), 0.28918776F, 1.5e-3F);
    EXPECT_NEAR(value.y(), 0.28918776F, 1.5e-3F);
    EXPECT_NEAR(value.z(), 0.28918776F, 1.5e-3F);
}

TEST_F(EmbreeImageTextureTests, KeepsAFileOfAnUnknownColorSpaceLinear) {
    auto const imagePath = path("unknown-color-space.exr");
    auto const pixels = std::array{0.5F, 0.25F, 0.125F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1});
    (void)context->create<flux::ImageTexture>(flux::ImageTextureSpec{
        .image = {
            .resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)},
            .colorSpace = "no-such-color-space"
        }
    });
    pool.build(*context);

    expectNear(sample({0.5F, 0.5F}), {0.5F, 0.25F, 0.125F, 1.0F});
}

TEST_F(EmbreeImageTextureTests, ConvertsTheColorSpaceOfTheFileToLinearRec709) {
    auto const imagePath = path("acescg.exr");
    auto const pixels = std::array{0.5F, 0.25F, 0.125F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1});
    (void)context->create<flux::ImageTexture>(flux::ImageTextureSpec{
        .image = {
            .resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}, .colorSpace = "acescg"
        }
    });
    pool.build(*context);

    // The ACEScg to Rec.709 matrix applied to the texel.
    expectNear(sample({0.5F, 0.5F}), {0.68667F, 0.21875F, 0.09988F, 1.0F});
}

TEST_F(EmbreeImageTextureTests, TakesTheColorSpaceOfAnUnnamedFileFromTheFileRules) {
    // OIIO gives its built-in config one file rule: the color space that the path names.
    auto const imagePath = path("file-rules.ACEScg.exr");
    auto const pixels = std::array{0.5F, 0.25F, 0.125F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1});
    (void)context->create<flux::ImageTexture>(flux::ImageTextureSpec{
        .image = {.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}}
    });
    pool.build(*context);

    expectNear(sample({0.5F, 0.5F}), {0.68667F, 0.21875F, 0.09988F, 1.0F});
}

TEST_F(EmbreeImageTextureTests, KeepsAnUnnamedFileThatOnlyTheDefaultRuleMatchesLinear) {
    auto const imagePath = path("default-rule.tif");
    auto const pixels = std::array{0.5F, 0.5F, 0.5F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1}, {}, flux::ImageComponentType::UNorm8);
    (void)context->create<flux::ImageTexture>(flux::ImageTextureSpec{
        .image = {.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}}
    });
    pool.build(*context);

    constexpr auto expected = 128.0F / 255.0F;
    expectNear(sample({0.5F, 0.5F}), {expected, expected, expected, 1.0F});
}

TEST_F(EmbreeImageTextureTests, DecodesUNorm8SRGB) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "SRGB.ppm", "srgb");

    auto const value = sample({0.5F, 0.5F});
    EXPECT_NEAR(value.x(), 0.03310477F, 2.5e-4F);
    EXPECT_NEAR(value.y(), 0.13286832F, 2.5e-4F);
    EXPECT_NEAR(value.z(), 0.31854678F, 2.5e-4F);
    EXPECT_FLOAT_EQ(value.w(), 1.0F);
}

TEST_F(EmbreeImageTextureTests, DecodesFiltersAndBuildsMipsForSingleChannelUNorm8SRGB) {
    auto const imagePath = path("gray-srgb-filter-2x2.tif");
    auto const componentNames = std::array<std::string_view, 1>{"Y"};
    auto const pixels = std::array{0.0F, 0.0F, 128.0F / 255.0F, 1.0F};
    flux::test::writeFloatImage(
        imagePath, pixels, {2, 2}, componentNames, flux::ImageComponentType::UNorm8
    );
    build(imagePath, "srgb", "linear");

    constexpr auto linearMidGray = 0.2158605F;
    constexpr auto expectedMean = (linearMidGray + 1.0F) * 0.25F;
    auto const pointValue = pool.getImpl().evalPoint4f(0, {0.25F, 0.25F});
    EXPECT_NEAR(pointValue.x(), linearMidGray, 2.5e-4F);
    EXPECT_FLOAT_EQ(pointValue.y(), pointValue.x());
    EXPECT_FLOAT_EQ(pointValue.z(), pointValue.x());
    EXPECT_FLOAT_EQ(pointValue.w(), 1.0F);

    auto const filteredValue = sample({0.5F, 0.5F});
    EXPECT_NEAR(filteredValue.x(), expectedMean, 2.0e-3F);
    EXPECT_FLOAT_EQ(filteredValue.y(), filteredValue.x());
    EXPECT_FLOAT_EQ(filteredValue.z(), filteredValue.x());
    EXPECT_FLOAT_EQ(filteredValue.w(), 1.0F);

    auto const mipValue = sample({0.1F, 0.1F}, {1.0F, 0.0F}, {0.0F, 1.0F});
    EXPECT_NEAR(mipValue.x(), expectedMean, 2.0e-3F);
    EXPECT_FLOAT_EQ(mipValue.y(), mipValue.x());
    EXPECT_FLOAT_EQ(mipValue.z(), mipValue.x());
    EXPECT_FLOAT_EQ(mipValue.w(), 1.0F);
}

TEST_F(EmbreeImageTextureTests, WrapsCoordinates) {
    build(std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "srgb");

    EXPECT_EQ(sample({1.25F, 0.25F}), sample({0.25F, 0.25F}));
}

TEST_P(EmbreeAxisAddressModeTests, AppliesAddressModeToEachAxis) {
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
    Axes, EmbreeAxisAddressModeTests,
    testing::Values(
        AxisAddressModeCase{"address_mode_u", {-0.25F, 0.25F}, {0.25F, -0.25F}},
        AxisAddressModeCase{"address_mode_v", {0.25F, -0.25F}, {-0.25F, 0.25F}}
    ),
    [](testing::TestParamInfo<AxisAddressModeCase> const &info) { return info.param.property; }
);

TEST_P(EmbreeAxisAddressModeTests, AppliesAddressModeToEachAxisOfATransposedImage) {
    auto const &parameter = GetParam();
    auto const imagePath = path("transposed-address-mode.exr");
    auto const componentNames = std::array<std::string_view, 1>{"Y"};
    auto const pixels = std::array{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    flux::test::writeFloatImage(
        imagePath, pixels, {3, 2}, componentNames, flux::ImageComponentType::Float32, 6
    );
    kira::Properties props;
    props.set("type", "image");
    props.set("path", flux::u8string(imagePath));
    props.set("filter_mode", std::string{"point"});
    props.set("address_mode", std::string{"border"});
    props.set(parameter.property, std::string{"clamp"});
    build(props);

    auto const inside = sample({0.25F, 0.25F}).x();
    EXPECT_NE(inside, 0.0F);
    EXPECT_EQ(sample(parameter.outsideOnClampedAxis).x(), inside);
    EXPECT_EQ(sample(parameter.outsideOnOtherAxis).x(), 0.0F);
}

TEST_F(EmbreeImageTextureTests, FiltersAcrossBorder) {
    build(
        std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "linear", "linear",
        "border"
    );

    EXPECT_EQ(sample({-0.25F, 0.25F}), flux::Vec4f{});
    expectNear(sample({0.0F, 0.25F}), {0.0F, 0.0F, 0.5F, 0.5F});
}

TEST_F(EmbreeImageTextureTests, AppliesComponentMappingAfterBorderFiltering) {
    build(
        std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "Texture2x2.ppm", "linear", "linear",
        "border", "1x0w"
    );

    EXPECT_EQ(sample({-0.25F, 0.25F}), (flux::Vec4f{1.0F, 0.0F, 0.0F, 0.0F}));
    expectNear(sample({0.0F, 0.25F}), {1.0F, 0.0F, 0.0F, 0.5F});
}

TEST_F(EmbreeImageTextureTests, AppliesScaleAndBiasAfterComponentMapping) {
    auto const imagePath = path("scale-bias.exr");
    auto const componentNames = std::array<std::string_view, 4>{"R", "G", "B", "A"};
    auto const pixels = std::array{0.25F, 0.5F, 0.75F, 1.0F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1}, componentNames);
    kira::Properties props;
    props.set("type", "image");
    props.set("path", flux::u8string(imagePath));
    props.set("filter_mode", std::string{"point"});
    props.set("component_mapping", std::string{"zyx1"});
    props.set("scale", flux::Vec4f{2.0F, 4.0F, 8.0F, 0.5F});
    props.set("bias", flux::Vec4f{1.0F, 0.25F, -1.0F, 0.25F});
    build(props);

    EXPECT_EQ(sample({0.5F, 0.5F}), (flux::Vec4f{2.5F, 2.25F, 1.0F, 0.75F}));
}

TEST_F(EmbreeImageTextureTests, EmptyPathSamplesAsZero) {
    build("", "linear");

    EXPECT_EQ(sample({0.5F, 0.5F}), flux::Vec4f{});
}

TEST_F(EmbreeImageTextureTests, AFileWhoseReadStopsInItsPixelsSamplesAsZero) {
    auto const fullPath = path("short-pixels-full.exr");
    auto pixels = std::array<float, 4 * 4 * 3>{};
    for (auto index = std::size_t{}; index < pixels.size(); ++index)
        pixels[index] = 0.25F + 0.5F * static_cast<float>(index % 3) / 2.0F;
    flux::test::writeFloatImage(fullPath, pixels, {4, 4});
    auto const imagePath = path("short-pixels.exr");
    std::filesystem::copy_file(
        fullPath, imagePath, std::filesystem::copy_options::overwrite_existing
    );
    std::filesystem::resize_file(imagePath, std::filesystem::file_size(fullPath) - 1);

    build(imagePath);

    // The footprint selects the 2x2 mip level, which the image cache makes from the 4x4 one.
    EXPECT_EQ(sample({0.5F, 0.5F}, {0.5F, 0.0F}, {0.0F, 0.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({0.25F, 0.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({0.25F, 0.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({0.75F, 0.5F}), flux::Vec4f{});
}

TEST_F(EmbreeImageTextureTests, SamplesANameThatIsNotAFileAsTheSameImageReadFromAFile) {
    auto const imagePath = path("memory-sampled.exr");
    auto const pixels = std::array{0.25F, 0.75F};
    flux::test::writeFloatImage(imagePath, pixels, {2, 1});
    auto fileSystem = std::make_unique<flux::test::InMemoryFileSystem>();
    fileSystem->addFile(flux::ResolvedPath{"memory/a.exr"}, imagePath);
    context = flux::Context::create(std::move(fileSystem));

    kira::Properties served;
    served.set("type", "image");
    served.set("path", "memory/a.exr");
    served.set("filter_mode", "point");
    (void)context->create<flux::Texture>(served);
    build(imagePath);

    for (auto const uv : {flux::Vec2f{0.25F, 0.5F}, flux::Vec2f{0.75F, 0.5F}}) {
        auto const fromMemory = pool.getImpl().eval4f(0, uv, {}, {});
        auto const fromFile = pool.getImpl().eval4f(1, uv, {}, {});
        EXPECT_EQ(fromMemory, fromFile);
    }
    EXPECT_EQ(
        pool.getImpl().eval4f(0, {0.75F, 0.5F}, {}, {}), (flux::Vec4f{0.75F, 0.75F, 0.75F, 1.0F})
    );
}

TEST_F(EmbreeImageTextureTests, SamplesSparseUdimTiles) {
    auto const dir = path("embree-udim-mixed");
    std::filesystem::create_directories(dir);
    auto const rgb = std::array<std::string_view, 3>{"R", "G", "B"};
    auto const gray = std::array<std::string_view, 1>{"Y"};
    flux::test::writeFloatImage(dir / "m.1001.exr", std::array{0.25F, 0.5F, 0.75F}, {1, 1}, rgb);
    flux::test::writeFloatImage(
        dir / "m.1012.exr", std::array{0.25F, 0.5F, 0.75F, 1.0F}, {2, 2}, gray,
        flux::ImageComponentType::Float32, 6
    );
    build(dir / "m.<UDIM>.exr", "linear", "point");

    EXPECT_EQ(sample({0.5F, 0.5F}), (flux::Vec4f{0.25F, 0.5F, 0.75F, 1.0F}));
    EXPECT_EQ(pool.getImpl().evalPoint4f(0, {0.5F, 0.5F}), (flux::Vec4f{0.25F, 0.5F, 0.75F, 1.0F}));
    // Tile 1002 is absent in this sparse set.
    EXPECT_EQ(sample({1.5F, 0.5F}), flux::Vec4f{});
    // Tile 1012 (u in [1, 2), v in [1, 2)) is 1-channel rotated 90 degrees.
    EXPECT_EQ(sample({1.25F, 1.25F}), (flux::Vec4f{1.0F, 1.0F, 1.0F, 1.0F}));
}

TEST_F(EmbreeImageTextureTests, RejectsOutOfBoundsUdimCoordinates) {
    auto const dir = path("embree-udim-oob");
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
    EXPECT_EQ(sample({0.5F, 0.5F}), (flux::Vec4f{1.0F, 0.0F, 0.0F, 1.0F}));
    EXPECT_EQ(sample({1.5F, 0.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({-0.1F, 0.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({10.1F, 0.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({0.5F, -0.1F}), flux::Vec4f{});
    EXPECT_EQ(sample({0.5F, 900.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({0.5F, 429496736.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({nan, 0.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({0.5F, nan}), flux::Vec4f{});
    EXPECT_EQ(sample({inf, 0.5F}), flux::Vec4f{});
    EXPECT_EQ(sample({-inf, 0.5F}), flux::Vec4f{});
}

TEST_F(EmbreeImageTextureTests, ClampsUdimTilesAtTileEdges) {
    auto const dir = path("embree-udim-clamp");
    std::filesystem::create_directories(dir);
    auto const gray = std::array<std::string_view, 1>{"Y"};
    flux::test::writeFloatImage(
        dir / "edge.1001.exr", std::array{0.0F, 1.0F, 0.0F, 1.0F}, {2, 2}, gray
    );
    build(dir / "edge.<UDIM>.exr", "linear", "linear", "wrap");

    // Per-tile clamp keeps u = 0.0 at 0.0 (no wrap bleed from u = 1.0).
    EXPECT_FLOAT_EQ(sample({0.0F, 0.5F}).x(), 0.0F);
    EXPECT_FLOAT_EQ(sample({0.9999F, 0.5F}).x(), 1.0F);
}

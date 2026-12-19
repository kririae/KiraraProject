#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "InMemoryFileSystem.h"
#include "TestUtils.h"
#include "flux/Core/FileSystem.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Scene/ImageAsset.h"

namespace {
class ImageAssetTests : public testing::Test {
protected:
    [[nodiscard]] static std::filesystem::path path(std::string_view filename) {
        return std::filesystem::path{FLUX_TEST_OUTPUT_DIR} / filename;
    }

    flux::ImageAssetPool pool;
};
} // namespace

TEST_F(ImageAssetTests, LoadsMetadataAndSharesTheSameName) {
    auto const imagePath = path("image-asset.exr");
    auto const componentNames = std::array<std::string_view, 3>{"R", "G", "B"};
    auto const pixels = std::array{
        1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0F,
    };
    flux::test::writeFloatImage(imagePath, pixels, {2, 2}, componentNames);

    auto const asset =
        pool.getOrCreate({.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}});
    auto const cached =
        pool.getOrCreate({.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}});

    EXPECT_EQ(asset, cached);
    EXPECT_EQ(asset->getExtent(), (flux::Vec2u{2, 2}));
    EXPECT_EQ(asset->getComponentCount(), 4);
    EXPECT_EQ(asset->getComponentType(), flux::ImageComponentType::Float32);
}

TEST_F(ImageAssetTests, UsesColorSpaceInPoolKey) {
    auto const imagePath = std::filesystem::path{FLUX_TEST_FIXTURES_DIR} / "SRGB.ppm";
    auto const linear =
        pool.getOrCreate({.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}});
    auto const srgb = pool.getOrCreate({
        .resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)},
        .colorSpace = std::string{flux::srgbTexture},
    });

    EXPECT_NE(linear, srgb);
    EXPECT_NE(linear->getId(), srgb->getId());
    EXPECT_EQ(
        pool.getOrCreate(
            {.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)},
             .colorSpace = std::string{flux::autoColorSpace}}
        ),
        srgb
    );
}

TEST_F(ImageAssetTests, SharesOneAssetAmongTheNamesOfLinearRec709) {
    auto const imagePath = path("linear-names.exr");
    auto const pixels = std::array{0.5F, 0.25F, 0.125F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1});

    auto const unnamed =
        pool.getOrCreate({.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}});
    auto const unknown = pool.getOrCreate(
        {.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)},
         .colorSpace = "no-such-color-space"}
    );
    auto const named = pool.getOrCreate(
        {.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)},
         .colorSpace = std::string{flux::linearRec709}}
    );

    EXPECT_EQ(unnamed, named);
    EXPECT_EQ(unknown, named);
}

TEST_F(ImageAssetTests, ChoosesSRGBTextureForUNorm8WithAtLeastThreeChannels) {
    struct Case {
        std::uint8_t channels;
        flux::ImageComponentType type;
        std::string_view expected;
    };
    using flux::ImageComponentType;
    constexpr auto srgb = flux::srgbTexture;
    constexpr auto linear = flux::linearRec709;
    auto const componentNames = std::array<std::string_view, 4>{"R", "G", "B", "A"};
    auto const pixels = std::array{0.25F, 0.5F, 0.75F, 1.0F};
    auto const cases = std::array{
        Case{1, ImageComponentType::UNorm8, linear},  Case{2, ImageComponentType::UNorm8, linear},
        Case{3, ImageComponentType::UNorm8, srgb},    Case{4, ImageComponentType::UNorm8, srgb},
        Case{3, ImageComponentType::Float16, linear}, Case{3, ImageComponentType::Float32, linear},
    };
    for (auto const &[channels, type, expected] : cases) {
        SCOPED_TRACE(
            testing::Message{} << "channels = " << static_cast<int>(channels)
                               << ", type = " << static_cast<int>(type)
        );
        auto const extension = type == ImageComponentType::UNorm8 ? ".tif" : ".exr";
        auto const imagePath = path(
            "color-space-" + std::to_string(channels) + "-" +
            std::to_string(static_cast<int>(type)) + extension
        );
        flux::test::writeFloatImage(
            imagePath, {pixels.data(), channels}, {1, 1}, {componentNames.data(), channels}, type
        );

        EXPECT_EQ(pool.chooseColorSpace(flux::ResolvedPath{flux::u8string(imagePath)}), expected);
    }
}

TEST_F(ImageAssetTests, DefaultMappingFollowsChannelPosition) {
    using Source = flux::ImageComponentSource;
    // Alpha-like names do not change the mapping.
    auto const componentNames = std::array<std::string_view, 4>{"A", "R", "G", "B"};
    auto const pixels = std::array{0.25F, 0.5F, 0.75F, 1.0F};
    auto const expected = std::array{
        flux::ImageComponentMapping{
            .r = Source::X, .g = Source::X, .b = Source::X, .a = Source::One
        },
        flux::ImageComponentMapping{.r = Source::X, .g = Source::X, .b = Source::X, .a = Source::Y},
        flux::ImageComponentMapping{},
        flux::ImageComponentMapping{},
    };
    for (auto count = std::uint8_t{1}; count <= 4; ++count) {
        SCOPED_TRACE(testing::Message{} << "components = " << static_cast<int>(count));
        auto const imagePath = path("channels-" + std::to_string(count) + ".exr");
        flux::test::writeFloatImage(
            imagePath, {pixels.data(), count}, {1, 1}, {componentNames.data(), count}
        );

        auto const asset =
            pool.getOrCreate({.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}});
        EXPECT_EQ(asset->getComponentCount(), count == 3 ? 4 : count);
        EXPECT_EQ(asset->getDefaultComponentMapping(), expected[count - 1]);
    }
}

TEST_F(ImageAssetTests, CollectsAssetsThatOnlyThePoolHolds) {
    auto const imagePath = path("image-asset-collect.exr");
    auto const componentNames = std::array<std::string_view, 1>{"Y"};
    auto const pixels = std::array{0.5F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1}, componentNames);

    auto asset = pool.getOrCreate({.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}});
    pool.collectGarbage();
    EXPECT_EQ(pool.size(), 1U);

    asset.reset();
    pool.collectGarbage();
    EXPECT_EQ(pool.size(), 0U);
}

namespace {
void writeMemoryFixture(std::filesystem::path const &imagePath) {
    auto const pixels = std::array{0.25F, 0.5F, 0.75F, 1.0F};
    flux::test::writeFloatImage(
        imagePath, pixels, {2, 1}, std::array<std::string_view, 2>{"Y", "A"},
        flux::ImageComponentType::Float16
    );
}
} // namespace

TEST_F(ImageAssetTests, GivesTheEmptyAssetForANameThatTheFileSystemCannotOpen) {
    auto const empty = pool.getOrCreate({});
    auto fileSystem = flux::test::InMemoryFileSystem{};
    auto memoryPool = flux::ImageAssetPool{&fileSystem};

    auto const missing =
        memoryPool.getOrCreate({.resolvedPath = flux::ResolvedPath{"memory/missing.exr"}});

    EXPECT_EQ(fileSystem.getOpenCount(), 1);
    EXPECT_EQ(missing->getExtent(), empty->getExtent());
    EXPECT_EQ(missing->getComponentCount(), empty->getComponentCount());
    EXPECT_EQ(missing->getComponentType(), empty->getComponentType());
}

TEST_F(ImageAssetTests, OpensARegularFileByPathWithAFileSystem) {
    auto const imagePath = path("memory-fixture-file.exr");
    writeMemoryFixture(imagePath);
    auto fileSystem = flux::test::InMemoryFileSystem{};
    auto memoryPool = flux::ImageAssetPool{&fileSystem};

    auto const asset =
        memoryPool.getOrCreate({.resolvedPath = flux::ResolvedPath{flux::u8string(imagePath)}});

    EXPECT_EQ(fileSystem.getOpenCount(), 0);
    EXPECT_EQ(asset->getExtent(), (flux::Vec2u{2, 1}));
}

TEST_F(ImageAssetTests, ChoosesTheColorSpaceOfANameThatIsNotAFileFromItsHeader) {
    auto const imagePath = path("memory-rgb8.tif");
    auto const pixels = std::array{0.25F, 0.5F, 0.75F};
    flux::test::writeFloatImage(imagePath, pixels, {1, 1}, {}, flux::ImageComponentType::UNorm8);
    auto fileSystem = flux::test::InMemoryFileSystem{};
    fileSystem.addFile(flux::ResolvedPath{"memory/a.tif"}, imagePath);
    auto memoryPool = flux::ImageAssetPool{&fileSystem};

    EXPECT_EQ(memoryPool.chooseColorSpace(flux::ResolvedPath{"memory/a.tif"}), flux::srgbTexture);
    EXPECT_EQ(
        memoryPool.chooseColorSpace(flux::ResolvedPath{"memory/missing.tif"}), flux::linearRec709
    );
}

namespace {
class CurrentPathGuard {
public:
    explicit CurrentPathGuard(std::filesystem::path const &next)
        : previous_(std::filesystem::current_path()) {
        std::filesystem::current_path(next);
    }

    ~CurrentPathGuard() {
        auto error = std::error_code{};
        std::filesystem::current_path(previous_, error);
    }

    CurrentPathGuard(CurrentPathGuard const &) = delete;
    CurrentPathGuard &operator=(CurrentPathGuard const &) = delete;

private:
    std::filesystem::path previous_;
};

class UnvalidatedUdimFileSystem final : public flux::FileSystem {
public:
    explicit UnvalidatedUdimFileSystem(
        flux::test::InMemoryFileSystem const &backing, std::vector<flux::UdimTilePath> tiles
    )
        : backing_(backing), tiles_(std::move(tiles)) {}

    [[nodiscard]] std::unique_ptr<flux::RandomAccessFile>
    open(flux::ResolvedPath const &resolvedPath) const override {
        return backing_.open(resolvedPath);
    }

    [[nodiscard]] std::string getExtension(flux::ResolvedPath const &resolvedPath) const override {
        return backing_.getExtension(resolvedPath);
    }

    [[nodiscard]] std::vector<flux::UdimTilePath>
    resolveUdimTiles(flux::ResolvedPath const & /*pattern*/) const override {
        return tiles_;
    }

private:
    flux::test::InMemoryFileSystem const &backing_;
    std::vector<flux::UdimTilePath> tiles_;
};
} // namespace

TEST_F(ImageAssetTests, DiscoversLocalUdimTilesIncludingRelativeNamesAndRejectsRepeatedTokens) {
    auto const dir = path("udim-discovery");
    std::filesystem::create_directories(dir);
    auto const pixels = std::array{0.25F, 0.5F, 0.75F};
    flux::test::writeFloatImage(dir / "m.1012.exr", pixels, {1, 1});
    flux::test::writeFloatImage(dir / "m.1001.exr", pixels, {1, 1});
    flux::test::writeFloatImage(dir / "m.1001.<UDIM>.exr", pixels, {1, 1});

    auto const tiles = pool.getOrCreateUdimTiles({
        .resolvedPath = flux::ResolvedPath{flux::u8string(dir / "m.<UDIM>.exr")},
    });
    ASSERT_EQ(tiles.size(), 2U);
    EXPECT_EQ(tiles[0].tileId, 1001U);
    EXPECT_EQ(tiles[1].tileId, 1012U);

    // Relative filename without a parent directory scans the working directory.
    {
        auto const guard = CurrentPathGuard{dir};
        auto const relativeTiles = pool.getOrCreateUdimTiles({
            .resolvedPath = flux::ResolvedPath{"m.<UDIM>.exr"},
        });
        ASSERT_EQ(relativeTiles.size(), 2U);
        EXPECT_EQ(relativeTiles[0].tileId, 1001U);
        EXPECT_EQ(relativeTiles[1].tileId, 1012U);
    }

    // Multiple <UDIM> tokens in one filename are rejected even if a matching file exists.
    EXPECT_TRUE(pool
                    .getOrCreateUdimTiles({
                        .resolvedPath =
                            flux::ResolvedPath{flux::u8string(dir / "m.<UDIM>.<UDIM>.exr")},
                    })
                    .empty());
}

TEST_F(ImageAssetTests, DiscoversVirtualFileSystemUdimTilesAndFiltersInvalidEntries) {
    auto const tile1x1 = path("vfs-udim-1x1.exr");
    auto const tile2x1 = path("vfs-udim-2x1.exr");
    flux::test::writeFloatImage(tile1x1, std::array{0.25F, 0.5F, 0.75F}, {1, 1});
    flux::test::writeFloatImage(
        tile2x1, std::array{0.25F, 0.5F, 0.75F, 0.5F, 0.25F, 0.75F}, {2, 1}
    );

    auto backing = flux::test::InMemoryFileSystem{};
    backing.addFile(flux::ResolvedPath{"memory/tex.1001.exr"}, tile1x1);
    backing.addFile(flux::ResolvedPath{"memory/tex.1001-dup.exr"}, tile2x1);
    backing.addFile(flux::ResolvedPath{"memory/tex.1002.exr"}, tile2x1);

    auto memoryPool = flux::ImageAssetPool{&backing};
    auto const discovered = memoryPool.getOrCreateUdimTiles({
        .resolvedPath = flux::ResolvedPath{"memory/tex.<UDIM>.exr"},
    });
    ASSERT_EQ(discovered.size(), 2U);
    EXPECT_EQ(discovered[0].tileId, 1001U);
    EXPECT_EQ(discovered[1].tileId, 1002U);

    auto unvalidated = UnvalidatedUdimFileSystem{
        backing,
        {
            {1000U, flux::ResolvedPath{"memory/tex.1001.exr"}},
            {1002U, flux::ResolvedPath{"memory/tex.1002.exr"}},
            {1001U, flux::ResolvedPath{"memory/tex.1001.exr"}},
            {1001U, flux::ResolvedPath{"memory/tex.1001-dup.exr"}},
            {10000U, flux::ResolvedPath{"memory/tex.1002.exr"}},
        },
    };
    auto filteredPool = flux::ImageAssetPool{&unvalidated};
    auto const filtered = filteredPool.getOrCreateUdimTiles({
        .resolvedPath = flux::ResolvedPath{"memory/tex.<UDIM>.exr"},
    });
    ASSERT_EQ(filtered.size(), 2U);
    EXPECT_EQ(filtered[0].tileId, 1001U);
    EXPECT_EQ(filtered[0].asset->getExtent(), (flux::Vec2u{1, 1}));
    EXPECT_EQ(filtered[1].tileId, 1002U);
    EXPECT_EQ(filtered[1].asset->getExtent(), (flux::Vec2u{2, 1}));
}

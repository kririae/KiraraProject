#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "TestUtils.h"
#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Sampling/AliasTable.h"
#include "flux/Sampling/Distribution2D.h"
#include "flux/Sampling/LightDistribution.h"
#include "flux/Sampling/LightTree.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Sampling/Warp.h"
#include "flux/Scene/Context.h"
#include "kira/Anyhow.h"

namespace {
struct SamplerResult {
    flux::Vec2f first;
    flux::Vec2f repeated;
    flux::Vec2f differentSample;
    flux::Vec2f differentPixel;
    float next;
};

__global__ void sampleIndependentSampler(flux::Sampler::Impl sampler, SamplerResult *result) {
    auto const pixel = flux::Vec2u{3U, 2U};
    auto const resolution = flux::Vec2u{16U, 9U};

    sampler.startPixelSample(pixel, 7U, resolution);
    result->first = sampler.get2D(flux::SampleUse::Pixel, 0);
    result->next = sampler.get1D(flux::SampleUse::Terminate, 0);

    sampler.startPixelSample(pixel, 7U, resolution);
    result->repeated = sampler.get2D(flux::SampleUse::Pixel, 0);

    sampler.startPixelSample(pixel, 8U, resolution);
    result->differentSample = sampler.get2D(flux::SampleUse::Pixel, 0);

    sampler.startPixelSample({4U, 2U}, 7U, resolution);
    result->differentPixel = sampler.get2D(flux::SampleUse::Pixel, 0);
}

template <std::size_t Dims> using Point = std::array<float, Dims>;

flux::Sampler::Impl makeSampler(std::string_view type) {
    auto context = flux::Context::create();
    kira::Properties properties;
    properties.set("type", std::string{type});
    return context->create<flux::Sampler>(properties)->getImpl();
}

/// Draws samples 0 to count - 1 of one dimension set of a pixel.
template <std::size_t Dims>
std::vector<Point<Dims>>
drawSobol(flux::Vec2u pixel, flux::SampleUse use, std::uint32_t depth, std::uint32_t count) {
    auto sampler = makeSampler("sobol");
    std::vector<Point<Dims>> points;
    for (std::uint32_t i = 0; i < count; ++i) {
        sampler.startPixelSample(pixel, i, {16U, 9U});
        if constexpr (Dims == 1) {
            points.push_back({sampler.get1D(use, depth)});
        } else if constexpr (Dims == 2) {
            auto const u = sampler.get2D(use, depth);
            points.push_back({u.x(), u.y()});
        } else {
            auto const u = sampler.get3D(use, depth);
            points.push_back({u.x(), u.y(), u.z()});
        }
    }
    return points;
}

/// \brief Tests whether \p points form a (t, m, s)-net in base 2.
///
/// Every elementary interval of volume 2^(t - m) must hold exactly 2^t points. Intervals of the
/// largest shapes suffice, since each coarser interval is a union of them.
template <std::size_t Dims> bool isNet(std::vector<Point<Dims>> const &points, int t) {
    auto const m = static_cast<int>(std::log2(points.size()));
    std::array<int, Dims> shape{};
    auto check = [&](auto &&self, std::size_t dim, int left) -> bool {
        if (dim + 1 == Dims) {
            shape[dim] = left;
            std::vector<int> counts(std::size_t{1} << (m - t), 0);
            for (auto const &point : points) {
                std::size_t cell = 0;
                for (std::size_t d = 0; d < Dims; ++d) {
                    EXPECT_GE(point[d], 0.0F);
                    EXPECT_LT(point[d], 1.0F);
                    auto const slot = static_cast<std::size_t>(std::ldexp(point[d], shape[d]));
                    cell = (cell << shape[d]) | slot;
                }
                ++counts[cell];
            }
            for (auto const count : counts)
                if (count != (1 << t))
                    return false;
            return true;
        }
        for (int bits = 0; bits <= left; ++bits) {
            shape[dim] = bits;
            if (!self(self, dim + 1, left - bits))
                return false;
        }
        return true;
    };
    return check(check, 0, m - t);
}

template <std::size_t Dims>
float correlation(std::vector<Point<Dims>> const &a, std::vector<Point<Dims>> const &b) {
    double sa = 0.0, sb = 0.0, sab = 0.0, saa = 0.0, sbb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sa += a[i][0];
        sb += b[i][0];
        sab += a[i][0] * b[i][0];
        saa += a[i][0] * a[i][0];
        sbb += b[i][0] * b[i][0];
    }
    auto const n = static_cast<double>(a.size());
    auto const covariance = sab / n - sa / n * (sb / n);
    return static_cast<float>(
        covariance / std::sqrt((saa / n - sa / n * (sa / n)) * (sbb / n - sb / n * (sb / n)))
    );
}

struct SobolDraw {
    float u1;
    flux::Vec2f u2;
    flux::Vec3f u3;
};

__global__ void drawSobolOnDevice(flux::Sampler::Impl sampler, SobolDraw *draws, int count) {
    for (int i = 0; i < count; ++i) {
        sampler.startPixelSample({5U, 3U}, static_cast<std::uint64_t>(i), {16U, 9U});
        draws[i] = {
            .u1 = sampler.get1D(flux::SampleUse::Terminate, 4),
            .u2 = sampler.get2D(flux::SampleUse::Pixel, 0),
            .u3 = sampler.get3D(flux::SampleUse::Bsdf, 2),
        };
    }
}

/// Number of samples that a sampler tells apart.
constexpr std::uint32_t numUnitSamples = 1U << 24U;

/// Returns the unit sample \p index of \c numUnitSamples, as \c toUnitFloat makes it.
[[nodiscard]] float unitSample(std::uint32_t index) { return static_cast<float>(index) * 0x1p-24F; }

/// Returns how many of all the unit samples select each light of \p sampler.
[[nodiscard]] std::vector<std::uint32_t> countSelections(flux::LightDistribution sampler) {
    std::vector<std::uint32_t> counts(sampler.numLights);
    for (std::uint32_t index = 0; index < numUnitSamples; ++index) {
        float pmf;
        ++counts[sampler.sample(unitSample(index), pmf)];
    }
    return counts;
}

/// Returns the light distribution of \p cdf, whose alias table is \p bins.
[[nodiscard]] flux::LightDistribution
makeLightDistribution(std::span<float const> cdf, std::vector<flux::AliasBin> &bins) {
    bins.resize(cdf.size());
    flux::buildAliasTable(cdf, bins);
    return {
        .cdf = cdf.data(),
        .bins = bins.data(),
        .sum = cdf.back(),
        .numLights = static_cast<std::uint32_t>(cdf.size()),
    };
}

[[nodiscard]] flux::LightTree makeLightTree(flux::LightTreeData const &data) {
    return {
        .nodes = data.nodes.data(),
        .parents = data.parents.data(),
        .leaves = data.leaves.data(),
        .numNodes = static_cast<std::uint32_t>(data.nodes.size()),
        .numLights = static_cast<std::uint32_t>(data.leaves.size()),
    };
}

[[nodiscard]] flux::LightBounds makeLight(
    flux::Vec3f lower, flux::Vec3f upper, float power, flux::DirectionCone normalBounds = {},
    bool twoSided = false
) {
    return {
        .bounds = {.lower = lower, .upper = upper},
        .normalBounds = normalBounds,
        .power = power,
        .twoSided = twoSided,
    };
}

[[nodiscard]] flux::DirectionCone facing(flux::Vec3f axis) {
    return {.axis = axis, .cosTheta = 1.0F};
}

void expectNodesBoundTheirLight(
    flux::LightTree tree, flux::Vec3f position, flux::Vec3f normal, std::uint32_t light
) {
    auto const leaf = tree.leaves[light];
    if (leaf == flux::LightTree::invalidNode ||
        !(tree.nodes[leaf].lightBounds.importance(position, normal) > 0.0F))
        return;
    for (auto node = tree.parents[leaf]; node != flux::LightTree::invalidNode;
         node = tree.parents[node])
        EXPECT_GT(tree.nodes[node].lightBounds.importance(position, normal), 0.0F)
            << light << ' ' << node;
}

std::uint32_t expectSelectionsMatchPMF(
    flux::LightTree tree, flux::Vec3f position, flux::Vec3f normal = flux::Vec3f{0.0F}
) {
    std::vector<std::uint32_t> counts(tree.numLights);
    std::vector<float> samplePMFs(tree.numLights);
    std::uint32_t numFailures = 0;
    for (std::uint32_t index = 0; index < numUnitSamples; ++index) {
        float pmf;
        auto const light = tree.sample(position, normal, unitSample(index), pmf);
        if (light == flux::LightTree::invalidSlot) {
            ++numFailures;
            EXPECT_EQ(pmf, 0.0F);
            continue;
        }
        ++counts.at(light);
        samplePMFs[light] = pmf;
    }

    auto const maxDepth = static_cast<float>(tree.numNodes / 2);
    auto const countTolerance = 2.0F + 4.0F * maxDepth;
    auto sum = 0.0F;
    for (std::uint32_t light = 0; light < tree.numLights; ++light) {
        auto const pmf = tree.pmf(position, normal, light);
        if (pmf == 0.0F)
            EXPECT_EQ(counts[light], 0U) << light;
        EXPECT_NEAR(static_cast<float>(counts[light]), pmf * 0x1p24F, countTolerance) << light;
        if (counts[light] != 0)
            EXPECT_NEAR(samplePMFs[light], pmf, 2.0F * maxDepth * 0x1p-24F * pmf) << light;
        expectNodesBoundTheirLight(tree, position, normal, light);
        sum += pmf;
    }
    auto const sumTolerance = (2.0F * maxDepth + static_cast<float>(tree.numLights)) * 0x1p-24F;
    if (numFailures == 0)
        EXPECT_NEAR(sum, 1.0F, sumTolerance);
    return numFailures;
}

// Weights 3, 3, 0, 2 over 8 give every bin a threshold of 0, 1/2 or 1, so that a count over all
// the unit samples is exact. They include a large bin that turns small, and a weight of zero.
constexpr auto aliasTestCDF = std::array{3.0F, 6.0F, 6.0F, 8.0F};
} // namespace

TEST(SamplerTests, MatchesUpperBoundAcrossTableSizes) {
    auto const values = std::array{0.0F, 1.0F, 1.0F, 3.0F, 7.0F, 8.0F, 13.0F, 21.0F, 34.0F};
    auto const targets = std::array{-1.0F, 0.0F, 1.0F, 2.0F, 7.0F, 20.0F, 34.0F, 35.0F};

    for (std::size_t size = 0; size <= values.size(); ++size) {
        for (auto const target : targets) {
            auto const expected = static_cast<std::size_t>(
                std::upper_bound(values.begin(), values.begin() + size, target) - values.begin()
            );
            EXPECT_EQ(flux::upperBoundIndex(values.data(), size, target), expected);
        }
    }
}

TEST(SamplerTests, ProducesTriangleBarycentricsFromScalarSamples) {
    auto const samples = std::array{0.0F, 0.125F, 0.5F, std::nextafter(1.0F, 0.0F)};

    for (auto const sample : samples) {
        auto const barycentric = flux::lowDiscrepancySampleTriangle(sample);
        EXPECT_GE(barycentric.x(), 0.0F);
        EXPECT_GE(barycentric.y(), 0.0F);
        EXPECT_LE(barycentric.x() + barycentric.y(), 1.0F);
    }
}

TEST(SamplerTests, ActivatesOnlyTheSamplerTheHostSets) {
    auto context = flux::Context::create();

    EXPECT_FALSE(context->getActiveSampler());
    auto first = context->create<flux::IndependentSampler>(kira::Properties{});
    EXPECT_FALSE(context->getActiveSampler());

    context->setActiveSampler(first);
    EXPECT_EQ(context->getActiveSampler().get(), first.get());
}

TEST(SamplerTests, TakesTheSampleOffsetFromItsProperties) {
    auto context = flux::Context::create();
    EXPECT_EQ(context->create<flux::IndependentSampler>(kira::Properties{})->getSampleOffset(), 0);

    kira::Properties properties;
    properties.set("type", "sobol");
    properties.set("sample_offset", std::int64_t{40});
    auto sampler = context->create<flux::Sampler>(properties);

    EXPECT_TRUE(properties.is_all_used());
    EXPECT_EQ(sampler->getSampleOffset(), 40);

    kira::Properties negative;
    negative.set("sample_offset", std::int64_t{-5});
    EXPECT_EQ(context->create<flux::IndependentSampler>(negative)->getSampleOffset(), 0);
}

TEST(SamplerTests, RecordsAChangeOfTheSampleOffset) {
    auto context = flux::Context::create();
    auto sampler = context->create<flux::IndependentSampler>(kira::Properties{});
    context->clearDirty();
    auto const version = context->getVersion();

    sampler->setSampleOffset(0);
    EXPECT_EQ(context->getVersion(), version);
    EXPECT_EQ(flux::getDirtyBits(*sampler), flux::Sampler::DirtyBits::None);

    sampler->setSampleOffset(7);
    EXPECT_GT(context->getVersion(), version);
    EXPECT_EQ(flux::getDirtyBits(*sampler), flux::Sampler::DirtyBits::SampleOffset);
}

TEST(SamplerTests, CreatesTheSelectedSamplerThroughTheBaseType) {
    auto context = flux::Context::create();
    kira::Properties properties;
    properties.set("type", "independent");

    auto sampler = context->create<flux::Sampler>(properties);

    EXPECT_TRUE(properties.is_all_used());
    EXPECT_NE(sampler.dynamicCast<flux::IndependentSampler>(), nullptr);

    kira::Properties invalid;
    invalid.set("type", "unknown");
    EXPECT_THROW((void)context->create<flux::Sampler>(invalid), kira::Anyhow);
    EXPECT_EQ(context->getNumContextObjects(), 1);
}

TEST(SamplerTests, DispatchesDeterministicPixelSequencesOnHost) {
    auto context = flux::Context::create();
    auto sampler = context->create<flux::Sampler>(kira::Properties{})->getImpl();

    sampler.startPixelSample({3U, 2U}, 7U, {16U, 9U});
    auto const first = sampler.get2D(flux::SampleUse::Pixel, 0);
    sampler.startPixelSample({3U, 2U}, 7U, {16U, 9U});

    EXPECT_EQ(sampler.get2D(flux::SampleUse::Pixel, 0), first);
}

TEST(SamplerTests, DispatchesDeterministicPixelSequences) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    auto const sampler = context->create<flux::Sampler>(kira::Properties{});
    flux::DeviceBuffer<SamplerResult> deviceResult(
        cudaStreamPerThread, flux::test::getCurrentCudaMemoryPool()
    );
    deviceResult.resize(1);
    sampleIndependentSampler<<<1, 1, 0, cudaStreamPerThread>>>(
        sampler->getImpl(), deviceResult.data()
    );
    flux::cudaCheck(cudaGetLastError());

    SamplerResult result{};
    deviceResult.copyToHost({&result, 1});
    flux::cudaCheck(cudaStreamSynchronize(cudaStreamPerThread));

    EXPECT_FLOAT_EQ(result.first.x(), result.repeated.x());
    EXPECT_FLOAT_EQ(result.first.y(), result.repeated.y());
    EXPECT_GE(result.first.x(), 0.0F);
    EXPECT_LT(result.first.x(), 1.0F);
    EXPECT_GE(result.first.y(), 0.0F);
    EXPECT_LT(result.first.y(), 1.0F);
    EXPECT_GE(result.next, 0.0F);
    EXPECT_LT(result.next, 1.0F);
    EXPECT_NE(result.first.x(), result.differentSample.x());
    EXPECT_NE(result.first.x(), result.differentPixel.x());

    deviceResult.clear();
    flux::cudaCheck(cudaStreamSynchronize(cudaStreamPerThread));
}

TEST(SamplerTests, SelectsLightsByPower) {
    auto const powers = std::array{1.0F, 2.0F};
    auto const powerCDF = flux::buildLightCDF(powers);
    std::vector<flux::AliasBin> bins;
    auto const sampler = makeLightDistribution(powerCDF, bins);
    float firstPMF;
    float lastPMF;
    auto const first = sampler.sample(0.0F, firstPMF);
    auto const last = sampler.sample(std::nextafter(1.0F, 0.0F), lastPMF);
    EXPECT_EQ(first, 0);
    EXPECT_EQ(last, 1);
    EXPECT_FLOAT_EQ(firstPMF, 1.0F / 3.0F);
    EXPECT_FLOAT_EQ(lastPMF, 2.0F / 3.0F);
    EXPECT_FLOAT_EQ(sampler.pmf(first), firstPMF);
    EXPECT_FLOAT_EQ(sampler.pmf(powers.size()), 0.0F);

    auto const single = flux::LightDistribution{.numLights = 1};
    float singlePMF;
    EXPECT_EQ(single.sample(0.5F, singlePMF), 0);
    EXPECT_FLOAT_EQ(singlePMF, 1.0F);
    EXPECT_FLOAT_EQ(single.pmf(0), 1.0F);

    float emptyPMF;
    auto const empty = flux::LightDistribution{}.sample(0.0F, emptyPMF);
    EXPECT_EQ(empty, std::numeric_limits<std::uint32_t>::max());
    EXPECT_FLOAT_EQ(emptyPMF, 0.0F);
}

TEST(SamplerTests, FallsBackToUniformSelectionWhenAllPowersAreZero) {
    auto const powers = std::array{0.0F, 0.0F, 0.0F};
    auto const powerCDF = flux::buildLightCDF(powers);

    EXPECT_EQ(powerCDF, (std::vector<float>{1.0F / 3.0F, 2.0F / 3.0F, 1.0F}));
}

TEST(SamplerTests, BoundsNegativeLightPowers) {
    auto const powers = std::array{-1.0F, 0.0F, 1.0F};
    auto const powerCDF = flux::buildLightCDF(powers);

    EXPECT_EQ(powerCDF, (std::vector<float>{0.0F, 0.0F, 1.0F}));
}

TEST(SamplerTests, KeepsPositiveLightsSelectableAcrossLargePowerRatios) {
    auto const powers = std::array{std::numeric_limits<float>::max(), 1.0F};
    auto const powerCDF = flux::buildLightCDF(powers);
    std::vector<flux::AliasBin> bins;
    auto const sampler = makeLightDistribution(powerCDF, bins);

    EXPECT_GT(countSelections(sampler)[1], 0U);
    EXPECT_GT(sampler.pmf(1), 0.0F);
}

TEST(SamplerTests, SelectsEachLightWithItsProbability) {
    // Weights 1 and 3 alternate over 512 lights, which gives thresholds of 1/2 and 1. A unit
    // sample times 512 needs more than 32 bits.
    std::vector<float> largeCDF(512);
    for (std::size_t light = 0; light < largeCDF.size(); ++light)
        largeCDF[light] = static_cast<float>(light / 2 * 4 + (light % 2 == 0 ? 1 : 4));

    auto const cdfs = std::array<std::span<float const>, 2>{aliasTestCDF, largeCDF};
    for (auto const cdf : cdfs) {
        SCOPED_TRACE(cdf.size());
        std::vector<flux::AliasBin> bins;
        auto const sampler = makeLightDistribution(cdf, bins);

        auto const counts = countSelections(sampler);
        for (std::uint32_t light = 0; light < counts.size(); ++light)
            EXPECT_EQ(static_cast<float>(counts[light]), sampler.pmf(light) * 0x1p24F) << light;
    }
}

TEST(SamplerTests, TreeSelectsEachLightWithItsPMF) {
    auto const zero = flux::Vec3f{0.0F};
    auto const lights = std::array{
        makeLight({0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F}, 4.0F),
        makeLight({4.0F, 0.0F, 0.0F}, {6.0F, 2.0F, 1.0F}, 2.0F),
        makeLight({0.0F, 5.0F, 0.0F}, {0.0F, 5.0F, 0.0F}, 1.0F),
        makeLight({0.0F, 5.0F, 0.0F}, {0.0F, 5.0F, 0.0F}, 0.0F),
        makeLight({0.0F, 5.0F, 0.0F}, {0.0F, 5.0F, 0.0F}, 2.0F),
        makeLight({8.0F, 1.0F, 0.0F}, {8.0F, 1.0F, 0.0F}, 3.0F),
        makeLight({2.0F, -3.0F, 1.0F}, {2.0F, -3.0F, 1.0F}, 1.0F),
        makeLight({-6.0F, 0.0F, 0.0F}, {-6.0F, 0.0F, 0.0F}, 2.0F, facing({1.0F, 0.0F, 0.0F})),
        makeLight({-6.0F, 0.0F, 0.0F}, {-6.0F, 0.0F, 0.0F}, 2.0F, facing({-1.0F, 0.0F, 0.0F})),
    };
    auto const data = flux::buildLightTree(lights);
    auto const tree = makeLightTree(data);

    auto const positions = std::array{
        flux::Vec3f{2.0F, 2.0F, 2.0F},     flux::Vec3f{0.5F, 0.5F, 0.5F},
        flux::Vec3f{0.0F, 5.0F, 0.0F},     flux::Vec3f{8.0F, 1.0F, 0.0F},
        flux::Vec3f{40.0F, -20.0F, 10.0F},
    };
    for (auto const position : positions) {
        SCOPED_TRACE(
            testing::Message() << position.x() << ' ' << position.y() << ' ' << position.z()
        );
        (void)expectSelectionsMatchPMF(tree, position);
        EXPECT_EQ(tree.pmf(position, zero, 3), 0.0F);
        EXPECT_EQ(tree.pmf(position, zero, lights.size()), 0.0F);
    }

    auto const beside = flux::Vec3f{-6.0F, 2.0F, 0.0F};
    EXPECT_GT(expectSelectionsMatchPMF(tree, beside), 0U);
    EXPECT_EQ(tree.pmf(beside, zero, 7), 0.0F);
}

TEST(SamplerTests, TreeWeighsEachChildByItsImportance) {
    auto const origin = flux::Vec3f{0.0F, 0.0F, 0.0F};
    auto const pmf = [&](std::span<flux::LightBounds const> lights, flux::Vec3f normal = {}) {
        auto const data = flux::buildLightTree(lights);
        return makeLightTree(data).pmf(origin, normal, 0);
    };

    EXPECT_FLOAT_EQ(
        pmf(std::array{
            makeLight({1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, 1.0F),
            makeLight({-2.0F, 0.0F, 0.0F}, {-2.0F, 0.0F, 0.0F}, 1.0F),
        }),
        0.8F
    );

    EXPECT_FLOAT_EQ(
        pmf(std::array{
            makeLight({-1.0F, -1.0F, -1.0F}, {1.0F, 1.0F, 1.0F}, 1.0F, facing({1.0F, 0.0F, 0.0F})),
            makeLight({3.0F, 0.0F, 0.0F}, {3.0F, 0.0F, 0.0F}, 1.0F),
        }),
        0.75F
    );

    EXPECT_FLOAT_EQ(
        pmf(std::array{
            makeLight({-1.0F, 0.0F, 0.0F}, {-1.0F, 0.0F, 0.0F}, 1.0F),
            makeLight({2.0F, 0.0F, 0.0F}, {2.0F, 0.0F, 0.0F}, 2.0F),
            makeLight({2.0F, 0.0F, 0.0F}, {2.0F, 0.0F, 0.0F}, 2.0F),
        }),
        0.5F
    );

    auto const toward =
        makeLight({1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, 1.0F, facing({-1.0F, 0.0F, 0.0F}));
    auto const away =
        makeLight({-1.0F, 0.0F, 0.0F}, {-1.0F, 0.0F, 0.0F}, 1.0F, facing({-1.0F, 0.0F, 0.0F}));
    auto twoSided = away;
    twoSided.twoSided = true;
    EXPECT_EQ(pmf(std::array{toward, away}), 1.0F);
    EXPECT_EQ(pmf(std::array{toward, twoSided}), 0.5F);

    auto const sideways = std::array{
        makeLight({1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, 1.0F),
        makeLight({0.0F, -1.0F, 0.0F}, {0.0F, -1.0F, 0.0F}, 1.0F),
    };
    EXPECT_EQ(pmf(sideways, {0.0F, 1.0F, 0.0F}), 0.0F);
    EXPECT_EQ(pmf(sideways), 0.5F);

    auto const across = flux::Vec3f{0.0F, 1.0F, 0.0F};
    auto const point = makeLight({0.0F, 5.0F, 0.0F}, {0.0F, 5.0F, 0.0F}, 1.0F);
    auto const box = makeLight({3.0F, -2.0F, -1.0F}, {7.0F, 2.0F, 1.0F}, 1.0F);
    auto tilted = box;
    tilted.normalBounds = {
        .axis = flux::Vec3f{1.0F, 1.0F, 0.0F}.normalize(), .cosTheta = std::sqrt(0.5F)
    };
    EXPECT_NEAR(pmf(std::array{tilted, point}), 0.375F, 1.0e-6F);
    EXPECT_FLOAT_EQ(pmf(std::array{box, point}, across), 0.375F);

    auto const quarterData = flux::buildLightTree(
        std::array{
            makeLight(origin, origin, 1.0F, facing({1.0F, 0.0F, 0.0F})),
            makeLight(origin, origin, 1.0F, facing({0.0F, 1.0F, 0.0F})),
        }
    );
    EXPECT_FLOAT_EQ(
        quarterData.nodes[0].lightBounds.importance({3.0F, -3.0F, 0.0F}, {}),
        2.0F * std::sqrt(0.5F) / 18.0F
    );
}

TEST(SamplerTests, TreeLetsEveryLightTakePartWhenNoPowerIsPositive) {
    auto const lights = std::array{
        makeLight({0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F}, 0.0F),
        makeLight({4.0F, 0.0F, 0.0F}, {4.0F, 0.0F, 0.0F}, -1.0F),
        makeLight({0.0F, 5.0F, 0.0F}, {0.0F, 5.0F, 0.0F}, 0.0F),
    };
    auto const data = flux::buildLightTree(lights);
    auto const tree = makeLightTree(data);

    auto const position = flux::Vec3f{2.0F, 2.0F, 2.0F};
    (void)expectSelectionsMatchPMF(tree, position);
    for (std::uint32_t light = 0; light < lights.size(); ++light)
        EXPECT_GT(tree.pmf(position, flux::Vec3f{0.0F}, light), 0.0F) << light;
}

TEST(SamplerTests, TreeOfOneLightSelectsItAndEmptyTreeSelectsNothing) {
    auto const position = flux::Vec3f{2.0F, 2.0F, 2.0F};
    auto const zero = flux::Vec3f{0.0F};
    auto const single = std::array{makeLight({0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F}, 4.0F)};
    auto const singleData = flux::buildLightTree(single);
    auto const singleTree = makeLightTree(singleData);
    for (auto const u : {0.0F, std::nextafter(1.0F, 0.0F)}) {
        float pmf;
        EXPECT_EQ(singleTree.sample(position, zero, u, pmf), 0U);
        EXPECT_EQ(pmf, 1.0F);
    }
    EXPECT_EQ(singleTree.pmf(position, zero, 0), 1.0F);

    auto const emptyData = flux::buildLightTree({});
    auto const emptyTree = makeLightTree(emptyData);
    float pmf;
    EXPECT_EQ(emptyTree.sample(position, zero, 0.0F, pmf), flux::LightTree::invalidSlot);
    EXPECT_EQ(pmf, 0.0F);
    EXPECT_EQ(emptyTree.pmf(position, zero, 0), 0.0F);
}

TEST(SamplerTests, RemapsAliasSamplesUniformly) {
    std::vector<flux::AliasBin> bins(aliasTestCDF.size());
    flux::buildAliasTable(aliasTestCDF, bins);

    // The remapped samples of an index are evenly spaced grids from 0, one per part of a bin that
    // selects it, so their mean lies below one half by at most half a spacing.
    std::vector<std::uint32_t> counts(bins.size());
    std::vector<double> sums(bins.size());
    for (std::uint32_t index = 0; index < numUnitSamples; ++index) {
        float remapped;
        auto const selected = flux::sampleAliasTable(
            bins.data(), static_cast<std::uint32_t>(bins.size()), unitSample(index), remapped
        );
        ASSERT_GE(remapped, 0.0F);
        ASSERT_LT(remapped, 1.0F);
        ++counts[selected];
        sums[selected] += remapped;
    }
    for (std::size_t index = 0; index < bins.size(); ++index) {
        if (counts[index] == 0)
            continue;
        auto const mean = sums[index] / counts[index];
        EXPECT_LE(mean, 0.5) << index;
        EXPECT_GE(mean, 0.5 - 0x1p-21) << index;
    }
}

TEST(SamplerTests, BuildsAndSamplesTwoDimensionalDistributions) {
    auto weights = std::array{1.0F, 3.0F, 0.0F, 0.0F};
    auto rows = std::array<float, 2>{};

    EXPECT_FLOAT_EQ(flux::buildCDF2D({2, 2}, weights, rows), 4.0F);
    auto const dist = flux::Distribution2D{
        .condCDF = weights.data(),
        .rowCDF = rows.data(),
        .extent = {2, 2},
    };

    EXPECT_FLOAT_EQ(dist.pdf({0.25F, 0.25F}), 1.0F);
    EXPECT_FLOAT_EQ(dist.pdf({0.75F, 0.25F}), 3.0F);
    EXPECT_FLOAT_EQ(dist.pdf({0.25F, 0.75F}), 0.0F);

    float pdf;
    auto const sample = dist.sample({0.5F, 0.5F}, pdf);
    EXPECT_GE(sample.x(), 0.5F);
    EXPECT_LT(sample.x(), 1.0F);
    EXPECT_GE(sample.y(), 0.0F);
    EXPECT_LT(sample.y(), 0.5F);
    EXPECT_FLOAT_EQ(pdf, 3.0F);
}

TEST(SamplerTests, BuildsTwoDimensionalDistributionsFromLargeWeights) {
    auto weights = std::array{
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
    };
    auto rows = std::array<float, 1>{};

    EXPECT_FLOAT_EQ(flux::buildCDF2D({3, 1}, weights, rows), std::numeric_limits<float>::max());
    EXPECT_NEAR(weights[0], 1.0F / 3.0F, 1.0e-6F);
    EXPECT_NEAR(weights[1], 2.0F / 3.0F, 1.0e-6F);
    EXPECT_FLOAT_EQ(weights[2], 1.0F);
    EXPECT_FLOAT_EQ(rows[0], 1.0F);
}

TEST(SamplerTests, BoundsNegativeTwoDimensionalWeights) {
    auto weights = std::array{-1.0F, 0.0F, 1.0F};
    auto rows = std::array<float, 1>{};

    EXPECT_FLOAT_EQ(flux::buildCDF2D({3, 1}, weights, rows), 1.0F);
    EXPECT_EQ(weights, (std::array{0.0F, 0.0F, 1.0F}));
    EXPECT_FLOAT_EQ(rows[0], 1.0F);
}

TEST(SamplerTests, SobolSamplesFollowTheDirectionNumbers) {
    // Reversed bits of the first 16 direction numbers of dimensions 1 and 2.
    constexpr std::uint32_t directions[2][16] = {
        {0x0001U, 0x0003U, 0x0005U, 0x000fU, 0x0011U, 0x0033U, 0x0055U, 0x00ffU, 0x0101U, 0x0303U,
         0x0505U, 0x0f0fU, 0x1111U, 0x3333U, 0x5555U, 0xffffU},
        {0x0001U, 0x0003U, 0x0006U, 0x0009U, 0x0017U, 0x003aU, 0x0071U, 0x00a3U, 0x0116U, 0x0339U,
         0x0677U, 0x09aaU, 0x1601U, 0x3903U, 0x7706U, 0xaa09U},
    };
    constexpr std::uint32_t seed = 0x635c77bdU;
    auto const expected = [&](int dim, std::uint32_t index) {
        std::uint32_t reversed = 0;
        for (int bit = 0; bit < 16; ++bit)
            reversed ^= ((index >> bit) & 1U) != 0U ? directions[dim - 1][bit] : 0U;
        return flux::toUnitFloat(flux::reverseBits(flux::owenScrambleReversed(reversed, seed)));
    };

    for (std::uint32_t index = 0; index < flux::SobolSampler::Impl::maxSamplesPerPixel; ++index) {
        ASSERT_EQ(flux::sobolSample<1>(index, seed), expected(1, index)) << index;
        ASSERT_EQ(flux::sobolSample<2>(index, seed), expected(2, index)) << index;
    }
}

TEST(SamplerTests, SobolPrefixesAreNets) {
    using flux::SampleUse;
    for (auto const pixel : {flux::Vec2u{0U, 0U}, flux::Vec2u{5U, 3U}}) {
        for (auto const [use, depth] :
             {std::pair{SampleUse::Pixel, 0U}, std::pair{SampleUse::Bsdf, 0U},
              std::pair{SampleUse::Light, 7U}, std::pair{SampleUse::Terminate, 31U}}) {
            for (std::uint32_t m = 0; m <= 10; ++m) {
                auto const count = 1U << m;
                EXPECT_TRUE(isNet(drawSobol<1>(pixel, use, depth, count), 0)) << "1D m=" << m;
                EXPECT_TRUE(isNet(drawSobol<2>(pixel, use, depth, count), 0)) << "2D m=" << m;
                if (m >= 1)
                    EXPECT_TRUE(isNet(drawSobol<3>(pixel, use, depth, count), 1)) << "3D m=" << m;
            }
        }
    }
}

TEST(SamplerTests, SobolFullPeriodIsANet) {
    // Short prefixes leave the high index bits constant, and their direction numbers then only
    // offset a block the scramble already randomizes. The full period exercises all of them.
    constexpr auto count = flux::SobolSampler::Impl::maxSamplesPerPixel;
    auto const pixel = flux::Vec2u{5U, 3U};
    EXPECT_TRUE(isNet(drawSobol<1>(pixel, flux::SampleUse::Terminate, 3, count), 0));
    EXPECT_TRUE(isNet(drawSobol<2>(pixel, flux::SampleUse::Pixel, 0, count), 0));
    EXPECT_TRUE(isNet(drawSobol<3>(pixel, flux::SampleUse::Bsdf, 2, count), 1));
}

TEST(SamplerTests, SobolDecorrelatesDimensionSets) {
    using flux::SampleUse;
    constexpr auto count = 4096U;
    auto const pixel = flux::Vec2u{5U, 3U};
    auto const light = drawSobol<3>(pixel, SampleUse::Light, 0, count);
    auto const bsdf = drawSobol<3>(pixel, SampleUse::Bsdf, 0, count);
    auto const nextBsdf = drawSobol<3>(pixel, SampleUse::Bsdf, 1, count);
    auto const otherPixel = drawSobol<3>({6U, 3U}, SampleUse::Bsdf, 0, count);
    auto const filter = drawSobol<2>(pixel, SampleUse::Pixel, 0, count);
    auto const lens = drawSobol<2>(pixel, SampleUse::Lens, 0, count);

    EXPECT_LT(std::abs(correlation(light, bsdf)), 0.05F);
    EXPECT_LT(std::abs(correlation(bsdf, nextBsdf)), 0.05F);
    EXPECT_LT(std::abs(correlation(bsdf, otherPixel)), 0.05F);
    EXPECT_LT(std::abs(correlation(filter, lens)), 0.05F);
}

TEST(SamplerTests, SobolMatchesOnHostAndDevice) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    constexpr int count = 256;
    auto sampler = makeSampler("sobol");
    flux::DeviceBuffer<SobolDraw> deviceDraws(
        cudaStreamPerThread, flux::test::getCurrentCudaMemoryPool()
    );
    deviceDraws.resize(count);
    drawSobolOnDevice<<<1, 1, 0, cudaStreamPerThread>>>(sampler, deviceDraws.data(), count);
    flux::cudaCheck(cudaGetLastError());
    std::vector<SobolDraw> draws(count);
    deviceDraws.copyToHost({draws.data(), draws.size()});
    flux::cudaCheck(cudaStreamSynchronize(cudaStreamPerThread));

    for (int i = 0; i < count; ++i) {
        sampler.startPixelSample({5U, 3U}, static_cast<std::uint64_t>(i), {16U, 9U});
        EXPECT_EQ(draws[i].u1, sampler.get1D(flux::SampleUse::Terminate, 4)) << i;
        EXPECT_EQ(draws[i].u2, sampler.get2D(flux::SampleUse::Pixel, 0)) << i;
        EXPECT_EQ(draws[i].u3, sampler.get3D(flux::SampleUse::Bsdf, 2)) << i;
    }

    deviceDraws.clear();
    flux::cudaCheck(cudaStreamSynchronize(cudaStreamPerThread));
}

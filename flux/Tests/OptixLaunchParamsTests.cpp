#include <gtest/gtest.h>

#include "flux/Optix/OptixLaunchParams.h"

TEST(OptixLaunchParamsTests, MapsConsecutivePathsToConsecutivePixelsOfOneSample) {
    flux::OptixLaunchParams params{};
    params.batch.accumSamples = 10;
    params.sampleOffset = 100;
    params.batch.film.width = 3;
    params.batch.film.height = 2;
    params.batch.samplesPerPixel = 4;

    auto const getSample = [&](std::uint32_t index) {
        auto const pixelCount = params.batch.film.width * params.batch.film.height;
        return params.getPathSample(flux::OptixPathIndex::unpack(index, pixelCount));
    };

    auto const first = getSample(0);
    EXPECT_EQ(first.pixel, (flux::Vec2u{0, 0}));
    EXPECT_EQ(first.pixelIndex, 0U);
    EXPECT_EQ(first.sampleIndex, 110);
    EXPECT_EQ(first.accumSampleIndex, 10);

    auto const lastPixelOfFirstSample = getSample(5);
    EXPECT_EQ(lastPixelOfFirstSample.pixel, (flux::Vec2u{2, 1}));
    EXPECT_EQ(lastPixelOfFirstSample.pixelIndex, 5U);
    EXPECT_EQ(lastPixelOfFirstSample.sampleIndex, 110);
    EXPECT_EQ(lastPixelOfFirstSample.accumSampleIndex, 10);

    auto const firstPixelOfSecondSample = getSample(6);
    EXPECT_EQ(firstPixelOfSecondSample.pixel, (flux::Vec2u{0, 0}));
    EXPECT_EQ(firstPixelOfSecondSample.pixelIndex, 0U);
    EXPECT_EQ(firstPixelOfSecondSample.sampleIndex, 111);
    EXPECT_EQ(firstPixelOfSecondSample.accumSampleIndex, 11);

    auto const last = getSample(23);
    EXPECT_EQ(last.pixel, (flux::Vec2u{2, 1}));
    EXPECT_EQ(last.pixelIndex, 5U);
    EXPECT_EQ(last.sampleIndex, 113);
    EXPECT_EQ(last.accumSampleIndex, 13);
}

TEST(OptixLaunchParamsTests, WeightsTheNewBatchAgainstExistingSamples) {
    flux::OptixLaunchParams params{};
    params.batch.accumSamples = 12;
    params.batch.samplesPerPixel = 4;

    EXPECT_FLOAT_EQ(params.batch.getSampleWeight(), 1.0F / 16.0F);
}

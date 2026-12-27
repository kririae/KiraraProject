#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "SceneUtils.h"
#include "TestUtils.h"
#include "flux/Core/ResolvedPath.h"
#include "flux/Integrator/PathIntegrator.h"
#include "flux/Optix/OptixAccumulationBuffer.h"
#include "flux/Optix/OptixDeviceSession.h"
#include "flux/Optix/OptixFilmDenoiser.h"
#include "flux/Optix/OptixHandler.h"
#include "flux/Optix/OptixMegaKernelIr.h"
#include "flux/Optix/OptixSbt.h"
#include "flux/Sampling/Sampler.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/EnvMapLight.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/TriangleMesh.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"
#include "kira/Anyhow.h"

namespace {
[[nodiscard]] kira::Properties
primitiveProperties(flux::TriangleMesh const &mesh, flux::BSDF const &bsdf) {
    kira::Properties properties;
    properties.set("geometry_ctx_id", static_cast<std::int64_t>(mesh.getContextId()));
    properties.set("bsdf_ctx_id", static_cast<std::int64_t>(bsdf.getContextId()));
    return properties;
}

[[nodiscard]] flux::TriangleMesh::Data triangleData() {
    return {
        .vertices = flux::test::sharedBuffer(
            flux::Vec3f{0.0F, 0.0F, 0.0F}, flux::Vec3f{1.0F, 0.0F, 0.0F},
            flux::Vec3f{0.0F, 1.0F, 0.0F}
        ),
        .triangles = flux::test::sharedBuffer(flux::Vec3u{0, 1, 2}),
    };
}

/// Renders \p samples samples into a new one-pixel color buffer and returns the pixel.
[[nodiscard]] flux::Spectrum renderPixel(
    flux::OptixDeviceSession const &session, flux::OptixHandler &handler,
    flux::Camera const &camera, std::uint32_t samples
) {
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}
    );
    flux::Film film{flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}};
    handler.render(camera, buffer, samples);
    buffer.download(film);
    return film.getChannel<flux::ColorChannel>()[0];
}

/// Downloads the color channel of \p buffer.
[[nodiscard]] std::vector<flux::Spectrum> downloadColor(flux::OptixAccumulationBuffer &buffer) {
    flux::Film film{buffer.getSpec()};
    buffer.download(film);
    auto const color = film.getChannel<flux::ColorChannel>();
    return {color.begin(), color.end()};
}

template <typename Value>
void expectNear(std::vector<Value> const &expected, std::vector<Value> const &actual) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t pixel = 0; pixel < expected.size(); ++pixel)
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(actual[pixel][axis], expected[pixel][axis], 1e-5F) << pixel;
}

/// A diffuse triangle under a constant environment.
/// The camera sees the triangle and the sky.
/// The samples of a pixel differ.
struct NoisyScene {
    flux::Ref<flux::Context> context;
    flux::Ref<flux::Camera> camera;
};

[[nodiscard]] NoisyScene makeNoisyScene() {
    NoisyScene scene{.context = flux::Context::create()};
    auto &context = *scene.context;
    flux::test::setActiveDefaults(context);
    context.setActiveEnvMap(context.create<flux::EnvMapLight>(kira::Properties{}));
    auto mesh = context.create<flux::TriangleMesh>(triangleData());
    auto bsdf = context.create<flux::DiffuseBSDF>(kira::Properties{});
    (void)context.create<flux::Primitive>(primitiveProperties(*mesh, *bsdf));
    kira::Properties cameraProperties;
    cameraProperties.set("position", flux::Vec3f{0.25F, 0.25F, 1.0F});
    cameraProperties.set("look_at", flux::Vec3f{0.25F, 0.25F, 0.0F});
    cameraProperties.set("fov", 60.0F);
    scene.camera = flux::Camera::create(cameraProperties);
    return scene;
}
} // namespace

TEST(OptixPipelineTests, RayQueriesMatchTraversalOnTheSameSession) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::OptixDeviceSession const session{0};
    if (!session.supportsRayQueryInRaygen()) {
        EXPECT_THROW((void)flux::getOptixRayQueryKernelIr(session), kira::Anyhow);
        return;
    }

    NoisyScene const scene{makeNoisyScene()};
    // The camera looks down at the diffuse triangle. Only secondary rays see the blocker.
    {
        auto blocker{triangleData()};
        blocker.vertices = flux::test::sharedBuffer(
            flux::Vec3f{-4.0F, -4.0F, 2.0F}, flux::Vec3f{0.0F, 4.0F, 2.0F},
            flux::Vec3f{4.0F, -4.0F, 2.0F}
        );
        auto const mesh{scene.context->create<flux::TriangleMesh>(std::move(blocker))};
        auto const bsdf{scene.context->create<flux::DiffuseBSDF>(kira::Properties{})};
        (void)scene.context->create<flux::Primitive>(primitiveProperties(*mesh, *bsdf));
    }

    auto const render{[&](std::span<char const> ir) {
        flux::OptixHandler handler{session, scene.context, ir};
        flux::OptixAccumulationBuffer buffer{
            session, flux::FilmSpec{flux::Vec2u{8, 8}, flux::FilmChannels::Color}
        };
        handler.render(*scene.camera, buffer, 8);
        return downloadColor(buffer);
    }};

    auto const traverse{flux::getOptixMegaKernelIr()};
    auto const query{flux::getOptixRayQueryKernelIr(session)};
    ASSERT_NE(traverse.data(), query.data());
    auto const expected{render(traverse)};
    expectNear(expected, render(query));
}

TEST(OptixPipelineTests, RendersNothingForZeroSamples) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::All}
    );

    EXPECT_EQ(handler.getContext(), context);
    EXPECT_EQ(handler.render(*camera, buffer, 0).paths, 0);
    EXPECT_EQ(buffer.getSampleCount(), 0);
    EXPECT_NO_THROW(handler.render(*camera, buffer, 4));
    EXPECT_EQ(handler.render(*camera, buffer, 0).paths, 0);
    EXPECT_EQ(buffer.getSampleCount(), 4);
    EXPECT_EQ(downloadColor(buffer), (std::vector<flux::Spectrum>{flux::Spectrum{}}));
}

TEST(OptixPipelineTests, ReportsTheShapeOfABuffer) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);

    auto const channels = flux::FilmChannels::Normal | flux::FilmChannels::Color;
    flux::OptixAccumulationBuffer buffer(session, flux::FilmSpec{flux::Vec2u{2, 3}, channels});
    EXPECT_EQ(buffer.getSpec(), (flux::FilmSpec{flux::Vec2u{2, 3}, channels}));
    EXPECT_EQ(buffer.getSampleCount(), 0);

    // A buffer without channels still counts samples.
    flux::OptixAccumulationBuffer empty(
        session, flux::FilmSpec{flux::Vec2u{2, 3}, flux::FilmChannels::None}
    );
    EXPECT_EQ(empty.getSpec().channels, flux::FilmChannels::None);
    EXPECT_EQ(handler.render(*camera, empty, 2).paths, 0U);
    EXPECT_EQ(empty.getSampleCount(), 2);
}

TEST(OptixPipelineTests, RejectsARenderBeyondThePathIndex) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);

    // 65535 pixels at 65538 samples are more paths than a 32-bit path index counts. The buffer
    // holds no channels, so it holds no storage.
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{255, 257}, flux::FilmChannels::None}
    );
    EXPECT_THROW(handler.render(*flux::Camera::create(), buffer, 65538), std::length_error);
    EXPECT_EQ(buffer.getSampleCount(), 0);
}

TEST(OptixPipelineTests, StartsTheSampleSequenceAtTheSamplerSampleOffset) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    // A diffuse triangle under a constant environment, so a sample's value depends on its index.
    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto sampler = context->create<flux::IndependentSampler>(kira::Properties{});
    context->setActiveSampler(sampler);
    context->setActiveEnvMap(context->create<flux::EnvMapLight>(kira::Properties{}));
    auto mesh = context->create<flux::TriangleMesh>(triangleData());
    auto bsdf = context->create<flux::DiffuseBSDF>(kira::Properties{});
    (void)context->create<flux::Primitive>(primitiveProperties(*mesh, *bsdf));
    kira::Properties cameraProperties;
    cameraProperties.set("position", flux::Vec3f{0.25F, 0.25F, 1.0F});
    cameraProperties.set("look_at", flux::Vec3f{0.25F, 0.25F, 0.0F});
    auto camera = flux::Camera::create(cameraProperties);

    // Renders with a fresh handler, so the offset reaches it through the sampler alone.
    auto const render = [&](std::uint64_t offset, std::uint32_t samples) {
        sampler->setSampleOffset(offset);
        flux::OptixDeviceSession const session{0};
        flux::OptixHandler handler(session, context);
        flux::OptixAccumulationBuffer buffer(
            session, flux::FilmSpec{flux::Vec2u{8, 8}, flux::FilmChannels::Color}
        );
        handler.render(*camera, buffer, samples);
        return downloadColor(buffer);
    };

    auto const first = render(0, 1);
    auto const second = render(1, 1);
    auto const both = render(0, 2);
    ASSERT_EQ(second.size(), first.size());
    ASSERT_EQ(both.size(), first.size());

    float difference = 0.0F;
    for (std::size_t pixel = 0; pixel < first.size(); ++pixel) {
        for (int axis = 0; axis < 3; ++axis) {
            difference = std::max(difference, std::abs(second[pixel][axis] - first[pixel][axis]));
            EXPECT_NEAR(both[pixel][axis], 0.5F * (first[pixel][axis] + second[pixel][axis]), 1e-5F)
                << pixel;
        }
    }
    EXPECT_GT(difference, 1e-3F);

    // An offset edit reaches a handler that already exists through sync.
    sampler->setSampleOffset(0);
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{8, 8}, flux::FilmChannels::Color}
    );
    handler.render(*camera, buffer, 1);
    sampler->setSampleOffset(1);
    handler.sync();
    buffer.clear();
    handler.render(*camera, buffer, 1);
    expectNear(second, downloadColor(buffer));
}

TEST(OptixPipelineTests, ContinuesAnAccumulationAcrossRenders) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto scene = makeNoisyScene();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, scene.context);
    constexpr auto spec = flux::FilmSpec{flux::Vec2u{8, 8}, flux::FilmChannels::Color};
    flux::OptixAccumulationBuffer whole(session, spec);
    flux::OptixAccumulationBuffer split(session, spec);

    handler.render(*scene.camera, whole, 4);
    handler.render(*scene.camera, split, 1);
    auto const firstSample = downloadColor(split);

    constexpr auto depthAndAlbedo =
        flux::FilmSpec{spec.resolution, flux::FilmChannels::Depth | flux::FilmChannels::Albedo};
    flux::OptixAccumulationBuffer auxiliary(session, depthAndAlbedo);
    handler.render(*scene.camera, auxiliary, 1);
    flux::Film outputs{depthAndAlbedo};
    auxiliary.download(outputs);
    auto const center = (outputs.getHeight() / 2) * outputs.getWidth() + outputs.getWidth() / 2;
    EXPECT_EQ(outputs.getChannel<flux::DepthChannel>()[center], (flux::Vec2f{1.0F, 1.0F}));
    EXPECT_EQ(outputs.getChannel<flux::AlbedoChannel>()[center], flux::Spectrum{0.5F});

    handler.render(*scene.camera, split, 3);

    EXPECT_EQ(whole.getSampleCount(), 4);
    EXPECT_EQ(split.getSampleCount(), 4);
    auto const expected = downloadColor(whole);
    EXPECT_NE(firstSample, expected);
    expectNear(expected, downloadColor(split));

    // The triangle and the compressed sky both have albedo 0.5 at every sample.
    constexpr auto guides = flux::FilmSpec{
        spec.resolution, spec.channels | flux::FilmChannels::Albedo | flux::FilmChannels::Normal |
                             flux::FilmChannels::Depth
    };
    flux::OptixAccumulationBuffer adaptive(
        session, guides, 8, {.noiseThreshold = 0.001F, .minSamples = 4}
    );
    handler.render(*scene.camera, adaptive, 4);
    ASSERT_GT(adaptive.getActivePixelCount(), 0U);
    ASSERT_LT(adaptive.getActivePixelCount(), expected.size());
    flux::Film firstBatch{guides};
    adaptive.download(firstBatch);
    handler.render(*scene.camera, adaptive, 4);

    flux::Film film{guides};
    adaptive.download(film);
    auto const albedo = film.getChannel<flux::AlbedoChannel>();
    auto const normal = film.getChannel<flux::NormalChannel>();
    auto const depth = film.getChannel<flux::DepthChannel>();
    auto const previous = firstBatch.getChannel<flux::DepthChannel>();
    bool mixedSecondBatch{false};
    for (std::size_t i = 0; i < depth.size(); ++i) {
        EXPECT_EQ(albedo[i], flux::Spectrum{0.5F}) << i;
        // A triangle hit adds one to both the normal's z component and the depth weight.
        EXPECT_EQ(normal[i].z(), depth[i].y()) << i;
        if (depth[i].y() != previous[i].y()) {
            auto const hits = 8.0F * depth[i].y() - 4.0F * previous[i].y();
            if (hits > 0.0F && hits < 4.0F)
                mixedSecondBatch = true;
        }
    }
    EXPECT_TRUE(mixedSecondBatch);

    // The guides average the first 16 samples with color, and every sample without it.
    // A triangle hit adds one to both the normal's z component and the depth weight.
    auto const render = [&](flux::FilmChannels color,
                            std::initializer_list<std::uint32_t> batches) {
        auto const channels = color | flux::FilmChannels::Albedo | flux::FilmChannels::Normal |
                              flux::FilmChannels::Depth;
        flux::OptixAccumulationBuffer buffer{session, flux::FilmSpec{spec.resolution, channels}};
        for (auto const samples : batches)
            handler.render(*scene.camera, buffer, samples);
        flux::Film result{buffer.getSpec()};
        buffer.download(result);
        return result;
    };

    // One lane must claim every remaining guide path.
    handler.setLaunchWaves(1e-9);
    auto const withColor = render(flux::FilmChannels::Color, {8, 16, 8});
    auto const withoutColor = render(flux::FilmChannels::None, {8, 16, 8});
    auto const firstSamples = render(flux::FilmChannels::None, {8, 8});

    auto const allDepth = withoutColor.getChannel<flux::DepthChannel>();
    auto const firstAlbedo = firstSamples.getChannel<flux::AlbedoChannel>();
    bool laterSamplesDiffer{false};
    for (std::size_t i = 0; i < allDepth.size(); ++i) {
        auto const allHits = allDepth[i].y();
        auto const firstHits = firstSamples.getChannel<flux::DepthChannel>()[i].y();
        EXPECT_EQ(withColor.getChannel<flux::DepthChannel>()[i].y(), allHits) << i;
        EXPECT_EQ(withColor.getChannel<flux::AlbedoChannel>()[i], firstAlbedo[i]) << i;
        EXPECT_NEAR(withoutColor.getChannel<flux::NormalChannel>()[i].z(), allHits, 1e-5F) << i;
        EXPECT_NEAR(withColor.getChannel<flux::NormalChannel>()[i].z(), firstHits, 1e-5F) << i;
        laterSamplesDiffer |= allHits != firstHits;
    }
    EXPECT_TRUE(laterSamplesDiffer);
}

TEST(OptixPipelineTests, RestartsAnAccumulationAfterClear) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto scene = makeNoisyScene();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, scene.context);
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{8, 8}, flux::FilmChannels::Color}
    );

    handler.render(*scene.camera, buffer, 2);
    auto const expected = downloadColor(buffer);
    handler.render(*scene.camera, buffer, 3);
    EXPECT_EQ(buffer.getSampleCount(), 5);

    buffer.clear();
    EXPECT_EQ(buffer.getSampleCount(), 0);
    handler.render(*scene.camera, buffer, 2);
    EXPECT_EQ(buffer.getSampleCount(), 2);
    expectNear(expected, downloadColor(buffer));
}

TEST(OptixPipelineTests, RemovesStalePixelsAfterClear) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}
    );
    flux::Film film{flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}};

    // A scale of NaN fills the pixel with NaN.
    kira::Properties nanProperties;
    nanProperties.set("scale", flux::Spectrum{std::numeric_limits<float>::quiet_NaN()});
    context->setActiveEnvMap(context->create<flux::EnvMapLight>(nanProperties));
    handler.sync();
    handler.render(*camera, buffer, 1);
    buffer.download(film);
    ASSERT_TRUE(std::isnan(film.getChannel<flux::ColorChannel>()[0].x()));

    kira::Properties lightProperties;
    lightProperties.set("scale", flux::Spectrum{0.25F, 0.5F, 0.75F});
    context->setActiveEnvMap(context->create<flux::EnvMapLight>(lightProperties));
    handler.sync();
    buffer.clear();
    handler.render(*camera, buffer, 1);
    buffer.download(film);
    EXPECT_EQ(film.getChannel<flux::ColorChannel>()[0], (flux::Spectrum{0.25F, 0.5F, 0.75F}));
}

TEST(OptixPipelineTests, LeavesTheSampleCountAloneWhenTheSceneChanges) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}
    );

    handler.render(*camera, buffer, 1);

    (void)context->create<flux::PointLight>(kira::Properties{});
    handler.sync();
    camera->setPosition({0.0F, 0.0F, 1.0F});
    context->setActiveSampler(context->create<flux::IndependentSampler>(kira::Properties{}));
    handler.sync();

    handler.render(*camera, buffer, 2);
    EXPECT_EQ(buffer.getSampleCount(), 3);
}

TEST(OptixPipelineTests, RendersTheSceneAsOfTheLastSync) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);

    kira::Properties lightProperties;
    lightProperties.set("scale", flux::Spectrum{0.25F, 0.5F, 0.75F});
    context->setActiveEnvMap(context->create<flux::EnvMapLight>(lightProperties));
    handler.sync();
    EXPECT_EQ(renderPixel(session, handler, *camera, 1), (flux::Spectrum{0.25F, 0.5F, 0.75F}));

    lightProperties.set("scale", flux::Spectrum{0.5F, 0.25F, 0.125F});
    context->setActiveEnvMap(context->create<flux::EnvMapLight>(lightProperties));
    EXPECT_EQ(renderPixel(session, handler, *camera, 1), (flux::Spectrum{0.25F, 0.5F, 0.75F}));

    handler.sync();
    EXPECT_EQ(renderPixel(session, handler, *camera, 1), (flux::Spectrum{0.5F, 0.25F, 0.125F}));
}

TEST(OptixPipelineTests, RejectsABufferOfAnotherSession) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();
    flux::OptixDeviceSession const ownerSession{0};
    flux::OptixDeviceSession const otherSession{0};
    flux::OptixHandler owner(ownerSession, context);
    flux::OptixHandler other(otherSession, context);
    flux::OptixAccumulationBuffer buffer(
        ownerSession, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}
    );

    EXPECT_THROW(other.render(*camera, buffer, 1), std::invalid_argument);
    EXPECT_EQ(buffer.getSampleCount(), 0);
    EXPECT_TRUE(other.hasFailed());
    EXPECT_NO_THROW(owner.render(*camera, buffer, 1));
    EXPECT_EQ(buffer.getSampleCount(), 1);
    EXPECT_FALSE(owner.hasFailed());
}

TEST(OptixPipelineTests, RejectsADownloadIntoAFilmOfAnotherShape) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);
    auto const colorOf = [](flux::Film const &film) {
        auto const color = film.getChannel<flux::ColorChannel>();
        return std::vector<flux::Spectrum>(color.begin(), color.end());
    };

    // Fill a one-pixel film with the first environment.
    kira::Properties properties;
    properties.set("scale", flux::Spectrum{0.25F, 0.5F, 0.75F});
    context->setActiveEnvMap(context->create<flux::EnvMapLight>(properties));
    handler.sync();
    flux::OptixAccumulationBuffer small(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}
    );
    flux::Film film{flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}};
    handler.render(*camera, small, 1);
    small.download(film);
    auto const expected = std::vector{flux::Spectrum{0.25F, 0.5F, 0.75F}};
    ASSERT_EQ(colorOf(film), expected);

    // A buffer of another resolution and a buffer of other channels hold the second environment.
    properties.set("scale", flux::Spectrum{0.5F, 0.25F, 0.125F});
    context->setActiveEnvMap(context->create<flux::EnvMapLight>(properties));
    handler.sync();
    flux::OptixAccumulationBuffer wide(
        session, flux::FilmSpec{flux::Vec2u{2, 1}, flux::FilmChannels::Color}
    );
    handler.render(*camera, wide, 1);
    EXPECT_THROW(wide.download(film), std::invalid_argument);
    EXPECT_EQ(colorOf(film), expected);

    flux::OptixAccumulationBuffer more(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::All}
    );
    handler.render(*camera, more, 1);
    EXPECT_THROW(more.download(film), std::invalid_argument);
    EXPECT_EQ(film.getSpec().channels, flux::FilmChannels::Color);
    EXPECT_EQ(colorOf(film), expected);
}

TEST(OptixPipelineTests, DenoisesIntoTheDenoisedColorAndLeavesTheColorAlone) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto scene = makeNoisyScene();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, scene.context);
    constexpr auto spec = flux::FilmSpec{
        flux::Vec2u{8, 8}, flux::FilmChannels::Color | flux::FilmChannels::Albedo |
                               flux::FilmChannels::Normal | flux::FilmChannels::DenoisedColor
    };
    flux::OptixAccumulationBuffer buffer(session, spec);
    flux::OptixFilmDenoiser denoiser(session, spec.resolution);
    handler.render(*scene.camera, buffer, 4);
    auto const noisy = downloadColor(buffer);

    denoiser.denoise(buffer.getImpl());

    flux::Film film{spec};
    buffer.download(film);
    auto const color = film.getChannel<flux::ColorChannel>();
    EXPECT_EQ(std::vector(color.begin(), color.end()), noisy);
    auto const denoised = film.getChannel<flux::DenoisedColorChannel>();
    EXPECT_TRUE(std::ranges::any_of(denoised, [](flux::Spectrum const &value) {
        return !(value == flux::Spectrum{});
    }));
}

TEST(OptixPipelineTests, RejectsAFilmWithoutTheDenoisedColorOrOfAnotherResolution) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    flux::OptixDeviceSession const session{0};
    flux::OptixFilmDenoiser denoiser(session, flux::Vec2u{8, 8});
    auto const guides =
        flux::FilmChannels::Color | flux::FilmChannels::Albedo | flux::FilmChannels::Normal;
    flux::OptixAccumulationBuffer withoutDenoisedColor(
        session, flux::FilmSpec{flux::Vec2u{8, 8}, guides}
    );
    flux::OptixAccumulationBuffer smaller(
        session, flux::FilmSpec{flux::Vec2u{8, 4}, guides | flux::FilmChannels::DenoisedColor}
    );

    EXPECT_THROW(denoiser.denoise(withoutDenoisedColor.getImpl()), std::invalid_argument);
    EXPECT_THROW(denoiser.denoise(smaller.getImpl()), std::invalid_argument);
}

TEST(OptixPipelineTests, RendersTheSameSamplesForAnyChunkSize) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    // The scene fills every channel, and some pixels miss.
    auto scene = makeNoisyScene();
    auto &context = *scene.context;

    struct Image {
        std::vector<flux::Vec3f> color;
        std::vector<flux::Vec3f> normal;
        std::vector<flux::Vec3f> albedo;
    };
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, scene.context);
    // A launch of one thread, which claims every chunk.
    handler.setLaunchWaves(1e-9);
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{8, 8}, flux::FilmChannels::All}
    );
    flux::Film film{flux::FilmSpec{flux::Vec2u{8, 8}, flux::FilmChannels::All}};
    auto const render = [&](std::uint32_t chunkSize) {
        kira::Properties props;
        props.set("chunk_size", chunkSize);
        context.setActiveIntegrator(context.create<flux::PathIntegrator>(props));
        handler.sync();
        buffer.clear();
        handler.render(*scene.camera, buffer, 8);
        buffer.download(film);
        auto const copy = [](auto span) {
            return std::vector<flux::Vec3f>(span.begin(), span.end());
        };
        return Image{
            .color = copy(film.getChannel<flux::ColorChannel>()),
            .normal = copy(film.getChannel<flux::NormalChannel>()),
            .albedo = copy(film.getChannel<flux::AlbedoChannel>()),
        };
    };

    auto const expected = render(1);
    for (auto const chunkSize : {0U, 3U, 8U, 64U}) {
        SCOPED_TRACE(chunkSize);
        auto const actual = render(chunkSize);
        expectNear(expected.color, actual.color);
        expectNear(expected.normal, actual.normal);
        expectNear(expected.albedo, actual.albedo);
    }
}

TEST(OptixPipelineTests, ReleasesContextAfterConstructionFails) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    flux::OptixDeviceSession const session{0};
    EXPECT_THROW((void)flux::OptixHandler(session, context, std::span<char const>{}), kira::Anyhow);
    EXPECT_EQ(context.getRefCount(), 1);

    auto camera = flux::Camera::create();
    flux::OptixHandler handler(session, context);
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::All}
    );
    EXPECT_NO_THROW(handler.render(*camera, buffer, 1));
}

TEST(OptixPipelineTests, RendersImageEnvironmentMapOnMiss) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    kira::Properties textureProps;
    textureProps.set("type", "image");
    textureProps.set(
        "path", flux::u8string(std::filesystem::path(FLUX_TEST_FIXTURES_DIR) / "Texture2x2.ppm")
    );
    kira::Properties lightProps;
    lightProps.set("texture", textureProps);
    context->setActiveEnvMap(context->create<flux::EnvMapLight>(lightProps));

    kira::Properties cameraProps;
    cameraProps.set("fov", 1.0e-4F);
    auto camera = flux::Camera::create(cameraProps);
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);

    auto const color = renderPixel(session, handler, *camera, 1);
    EXPECT_NEAR(color.x(), 0.5F, 1.0e-5F);
    EXPECT_NEAR(color.y(), 0.5F, 1.0e-5F);
    EXPECT_NEAR(color.z(), 0.5F, 1.0e-5F);
}

TEST(OptixPipelineTests, SyncFailsForGoodWithoutAnActiveIntegratorOrSampler) {
    if (!flux::test::hasCudaMemoryPoolSupport())
        GTEST_SKIP() << "Stream-ordered CUDA allocation is unavailable";

    auto context = flux::Context::create();
    flux::test::setActiveDefaults(*context);
    auto camera = flux::Camera::create();
    flux::OptixDeviceSession const session{0};
    flux::OptixHandler handler(session, context);
    flux::OptixAccumulationBuffer buffer(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}
    );
    auto const integratorId = context->getActiveIntegrator()->getContextId();
    auto const samplerId = context->getActiveSampler()->getContextId();

    context->remove(integratorId);
    EXPECT_FALSE(handler.hasFailed());
    EXPECT_THROW(handler.sync(), kira::Anyhow);
    EXPECT_TRUE(handler.hasFailed());

    // Fixing the context does not revive the handler.
    context->setActiveIntegrator(context->create<flux::PathIntegrator>(kira::Properties{}));
    EXPECT_NO_THROW(handler.sync());
    EXPECT_EQ(handler.render(*camera, buffer, 1).paths, 0);
    EXPECT_EQ(buffer.getSampleCount(), 0);
    EXPECT_TRUE(handler.hasFailed());

    // A new handler renders the fixed context, and fails when the sampler is gone.
    flux::OptixHandler replacement(session, context);
    flux::OptixAccumulationBuffer replacementBuffer(
        session, flux::FilmSpec{flux::Vec2u{1, 1}, flux::FilmChannels::Color}
    );
    EXPECT_EQ(replacement.render(*camera, replacementBuffer, 1).paths, 1);
    EXPECT_FALSE(replacement.hasFailed());

    context->remove(samplerId);
    EXPECT_THROW(replacement.sync(), kira::Anyhow);
    EXPECT_TRUE(replacement.hasFailed());
}

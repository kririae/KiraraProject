#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "TestUtils.h"
#include "flux/Sampling/LightPowerDistribution.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Scene/LightTableData.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/SceneTableData.h"
#include "flux/Scene/TriangleMesh.h"
#include "flux/Shading/EDF.h"

namespace {
[[nodiscard]] flux::TriangleMesh::Data triangle() {
    using flux::test::sharedBuffer;
    return {
        .vertices = sharedBuffer(
            flux::Vec3f{0.0F, 0.0F, 0.0F}, flux::Vec3f{1.0F, 0.0F, 0.0F},
            flux::Vec3f{0.0F, 1.0F, 0.0F}
        ),
        .triangles = sharedBuffer(flux::Vec3u{0, 1, 2}),
    };
}

[[nodiscard]] flux::Ref<flux::Primitive> makePrimitive(
    flux::Context &context, flux::Ref<flux::TriangleMesh const> const &mesh,
    flux::Ref<flux::EDF const> const &edf = {}
) {
    kira::Properties properties;
    properties.set("geometry_ctx_id", static_cast<std::int64_t>(mesh->getContextId()));
    if (edf)
        properties.set("edf_ctx_id", static_cast<std::int64_t>(edf->getContextId()));
    return context.create<flux::Primitive>(properties);
}

[[nodiscard]] flux::Ref<flux::EDF> makeEDF(flux::Context &context, flux::Spectrum const &radiance) {
    kira::Properties properties;
    properties.set("radiance", radiance);
    return context.create<flux::ConstantEDF>(properties);
}

[[nodiscard]] flux::Ref<flux::EDF> makeShaderEDF(flux::Context &context, bool mayEmit) {
    return context.create<flux::ShaderEDF>(
        flux::ShaderAssetSpec{.source = mayEmit ? "emits" : "emitsNothing", .mayEmit = mayEmit},
        std::vector<std::uint32_t>{}
    );
}

[[nodiscard]] std::array<float, 12> scaled(float s) {
    return {
        s, 0.0F, 0.0F, 0.0F, 0.0F, s, 0.0F, 0.0F, 0.0F, 0.0F, s, 0.0F,
    };
}

flux::Ref<flux::PointLight>
makePointLight(flux::Context &context, flux::Spectrum const &intensity = {1.0F, 1.0F, 1.0F}) {
    kira::Properties properties;
    properties.set("position", flux::Vec3f{0.0F, 0.0F, 1.0F});
    properties.set("intensity", intensity);
    return context.create<flux::PointLight>(properties);
}

[[nodiscard]] float getPmf(flux::LightTableData const &table, std::uint32_t slot) {
    return table.getLightSampler().power.pmf(slot);
}

[[nodiscard]] flux::LightSampler
getLightSampler(flux::LightTableData const &table, flux::LightSamplerType type) {
    auto sampler = table.getLightSampler();
    sampler.type = type;
    return sampler;
}

/// Checks that the slot maps and handles name each other for every primitive.
void expectConsistentSlots(flux::SceneTableData const &scene, flux::LightTableData const &table) {
    ASSERT_EQ(table.slots.primSlots.size(), scene.primitives.size());
    ASSERT_EQ(table.lights.primVolumeScales.size(), scene.primitives.size());

    // A primitive with a slot has an EDF, and its handle names it.
    for (std::uint32_t index = 0; index < scene.primitives.size(); ++index) {
        auto const slot = table.slots.primSlots[index];
        if (scene.primitives[index].isHole())
            EXPECT_EQ(slot, flux::LightTableData::invalidSlot);
        if (slot == flux::LightTableData::invalidSlot)
            continue;
        EXPECT_TRUE(scene.primitives[index].hasEDF());
        ASSERT_LT(slot, table.slots.handles.size());
        EXPECT_EQ(
            table.slots.handles[slot],
            (flux::LightHandle{.type = flux::LightType::Primitive, .index = index})
        );
    }

    // Every handle maps back to its slot.
    for (std::uint32_t slot = 0; slot < table.slots.handles.size(); ++slot) {
        auto const handle = table.slots.handles[slot];
        if (handle.type == flux::LightType::Primitive)
            EXPECT_EQ(table.slots.primSlots[handle.index], slot);
        if (handle.type == flux::LightType::EnvMap)
            EXPECT_EQ(table.slots.envMapSlot, slot);
    }
}
} // namespace

TEST(LightTableTests, BuildsEmptyTablesFromAnEmptyContext) {
    auto const context = flux::Context::create();

    auto table = flux::LightTableData{};
    table.build(*context, std::nullopt);

    EXPECT_TRUE(table.lights.points.empty());
    EXPECT_TRUE(table.lights.primVolumeScales.empty());
    EXPECT_TRUE(table.slots.handles.empty());
    EXPECT_TRUE(table.slots.cdf.empty());
    EXPECT_TRUE(table.slots.primSlots.empty());
    EXPECT_EQ(table.slots.envMapSlot, flux::LightTableData::invalidSlot);
}

TEST(LightTableTests, GivesASlotToAShaderEDFOnlyIfItsShaderMayEmit) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeShaderEDF(*context, true));
    (void)makePrimitive(*context, mesh, makeEDF(*context, {2.0F, 2.0F, 2.0F}));
    (void)makePrimitive(*context, mesh, makeShaderEDF(*context, false));

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightTableData{};
    table.build(*context, std::nullopt);

    // A shader EDF that may emit weighs 1. One that cannot emit is no light: it has no slot and
    // no device EDF.
    expectConsistentSlots(scene, table);
    EXPECT_NEAR(getPmf(table, table.slots.primSlots[0]), 1.0F / 3.0F, 1.0e-6F);
    EXPECT_NEAR(getPmf(table, table.slots.primSlots[1]), 2.0F / 3.0F, 1.0e-6F);
    EXPECT_EQ(table.slots.primSlots[2], flux::LightTableData::invalidSlot);
    EXPECT_FALSE(scene.primitives[2].hasEDF());
}

TEST(LightTableTests, IndexesEmittersByPrimitiveIndexAroundAHole) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const edf = makeEDF(*context, {1.0F, 1.0F, 1.0F});
    (void)makePrimitive(*context, mesh, edf);
    makePrimitive(*context, mesh)->setTransform(scaled(3.0F));
    makePrimitive(*context, mesh, edf)->setVisible(false);
    makePrimitive(*context, mesh, edf)->setTransform(scaled(2.0F));

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightTableData{};
    table.build(*context, 1.0F);

    // The hidden emitter at index 2 is a hole and gets no slot.
    ASSERT_EQ(scene.primitives.size(), 4);
    ASSERT_TRUE(scene.primitives[2].isHole());
    expectConsistentSlots(scene, table);
    EXPECT_NE(table.slots.primSlots[0], flux::LightTableData::invalidSlot);
    EXPECT_EQ(table.slots.primSlots[1], flux::LightTableData::invalidSlot);
    EXPECT_EQ(table.slots.primSlots[2], flux::LightTableData::invalidSlot);
    EXPECT_NE(table.slots.primSlots[3], flux::LightTableData::invalidSlot);

    // The emitter after the hole is selected by its own index.
    EXPECT_GT(getPmf(table, table.slots.primSlots[3]), 0.0F);

    EXPECT_FLOAT_EQ(table.lights.primVolumeScales[0], 1.0F);
    EXPECT_FLOAT_EQ(table.lights.primVolumeScales[1], 0.0F);
    EXPECT_FLOAT_EQ(table.lights.primVolumeScales[2], 0.0F);
    EXPECT_FLOAT_EQ(table.lights.primVolumeScales[3], 8.0F);
}

TEST(LightTableTests, RebuildingMatchesABuildFromScratch) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const edf = makeEDF(*context, {1.0F, 1.0F, 1.0F});
    (void)makePrimitive(*context, mesh, edf);
    auto const hidden = makePrimitive(*context, mesh, edf);
    (void)makePrimitive(*context, mesh, edf);
    makePointLight(*context);

    auto table = flux::LightTableData{};
    table.build(*context, 1.0F);

    hidden->setVisible(false);
    table.build(*context, std::nullopt);
    auto scene = flux::SceneTableData{};
    scene.build(*context);

    auto fresh = flux::LightTableData{};
    fresh.build(*context, std::nullopt);

    expectConsistentSlots(scene, table);
    EXPECT_EQ(table.lights.points.size(), fresh.lights.points.size());
    EXPECT_EQ(table.lights.primVolumeScales, fresh.lights.primVolumeScales);
    EXPECT_EQ(table.slots.handles, fresh.slots.handles);
    EXPECT_EQ(table.slots.cdf, fresh.slots.cdf);
    EXPECT_EQ(table.slots.primSlots, fresh.slots.primSlots);
    EXPECT_EQ(table.slots.envMapSlot, flux::LightTableData::invalidSlot);
    EXPECT_EQ(table.slots.firstBoundedSlot, fresh.slots.firstBoundedSlot);
    EXPECT_EQ(table.slots.rootCDF, fresh.slots.rootCDF);
    EXPECT_EQ(table.slots.tree.parents, fresh.slots.tree.parents);
    EXPECT_EQ(table.slots.tree.leaves, fresh.slots.tree.leaves);
    EXPECT_EQ(table.slots.tree.nodes, fresh.slots.tree.nodes);
}

TEST(LightTableTests, GivesTheInfiniteLightsTheSlotsBeforeTheTree) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const primitive = makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}));
    auto const point = makePointLight(*context);

    auto const treePower = static_cast<float>(
        static_cast<double>(point->estimatePower()) +
        static_cast<double>(primitive->estimatePower())
    );
    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightTableData{};
    table.build(*context, treePower);

    expectConsistentSlots(scene, table);
    EXPECT_EQ(table.slots.envMapSlot, 0);
    EXPECT_EQ(table.slots.firstBoundedSlot, 1);
    EXPECT_EQ(table.slots.tree.leaves.size(), 2);
    EXPECT_EQ(table.slots.rootCDF, (std::vector<float>{0.5F, 1.0F}));
}

TEST(LightTableTests, WeighsTheTreeInTheRootByThePositivePowersOfItsLights) {
    auto context = flux::Context::create();
    (void)makePointLight(*context, {0.0F, 0.0F, 0.0F});

    auto table = flux::LightTableData{};
    table.build(*context, 1.0F);

    EXPECT_EQ(table.slots.tree.leaves.size(), 1);
    EXPECT_EQ(table.slots.rootCDF, (std::vector<float>{1.0F, 1.0F}));
}

TEST(LightTableTests, TreeSamplerSelectsEachLightWithItsPMF) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const edf = makeEDF(*context, {1.0F, 1.0F, 1.0F});
    (void)makePrimitive(*context, mesh, edf);
    makePrimitive(*context, mesh, edf)
        ->setTransform({
            2.0F,
            0.0F,
            0.0F,
            10.0F,
            0.0F,
            2.0F,
            0.0F,
            0.0F,
            0.0F,
            0.0F,
            2.0F,
            0.0F,
        });

    auto table = flux::LightTableData{};
    table.build(*context, 2.0F);
    auto const sampler = getLightSampler(table, flux::LightSamplerType::Tree);

    auto const lights = std::array{
        flux::LightHandle{.type = flux::LightType::EnvMap, .index = 0},
        flux::LightHandle{.type = flux::LightType::Primitive, .index = 0},
        flux::LightHandle{.type = flux::LightType::Primitive, .index = 1},
    };
    auto const ctx = flux::LightSamplingContext{.position = {0.25F, 0.25F, 1.0F}};
    constexpr std::uint32_t numSamples = 1U << 24U;
    std::array<double, lights.size()> counts{};
    for (std::uint32_t index = 0; index < numSamples; ++index) {
        auto const selected = sampler.sample(ctx, static_cast<float>(index) * 0x1p-24F);
        auto const light = std::ranges::find(lights, selected.light) - lights.begin();
        ASSERT_LT(light, lights.size());
        counts[light] += 1.0;
    }

    for (std::size_t light = 0; light < lights.size(); ++light)
        EXPECT_NEAR(counts[light], sampler.pmf(ctx, lights[light]) * numSamples, 8.0) << light;
}

TEST(LightTableTests, BoundsEachLightInWorldSpace) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}))
        ->setTransform({
            1.0F,
            -1.0F,
            0.0F,
            3.0F,
            1.0F,
            1.0F,
            0.0F,
            4.0F,
            0.0F,
            0.0F,
            1.0F,
            5.0F,
        });

    (void)makePointLight(*context);

    auto table = flux::LightTableData{};
    table.build(*context, std::nullopt);
    auto const &tree = table.slots.tree;
    ASSERT_EQ(table.slots.firstBoundedSlot, 0);

    // The corners of the triangle's box (0, 0, 0) to (1, 1, 0) map to (3, 4), (4, 5), (2, 5),
    // and (3, 6) in x and y.
    auto const &emitter = tree.nodes[tree.leaves[table.slots.primSlots[0]]];
    EXPECT_EQ(emitter.bounds.lower, (flux::Vec3f{2.0F, 4.0F, 5.0F}));
    EXPECT_EQ(emitter.bounds.upper, (flux::Vec3f{4.0F, 6.0F, 5.0F}));

    // The box of a point light is its position. Point lights take the first bounded slots.
    ASSERT_EQ(table.slots.handles[0].type, flux::LightType::Point);
    auto const &point = tree.nodes[tree.leaves[0]];
    EXPECT_EQ(point.bounds.lower, (flux::Vec3f{0.0F, 0.0F, 1.0F}));
    EXPECT_EQ(point.bounds.upper, (flux::Vec3f{0.0F, 0.0F, 1.0F}));
}

TEST(LightTableTests, TreeSamplerSelectsABlackEnvironmentMapAloneAsThePowerSamplerDoes) {
    auto context = flux::Context::create();

    auto table = flux::LightTableData{};
    table.build(*context, 0.0F);

    auto const envMap = flux::LightHandle{.type = flux::LightType::EnvMap, .index = 0};
    auto const ctx = flux::LightSamplingContext{};
    for (auto const type : {flux::LightSamplerType::Power, flux::LightSamplerType::Tree}) {
        auto const sampler = getLightSampler(table, type);
        for (auto const u : {0.25F, 0.75F}) {
            auto const selected = sampler.sample(ctx, u);
            EXPECT_EQ(selected.light, envMap) << u;
            EXPECT_EQ(selected.pmf, 1.0F) << u;
        }
        EXPECT_EQ(sampler.pmf(ctx, envMap), 1.0F);
    }
}

TEST(LightTableTests, GivesNoSlotAndNoDeviceEDFToAnEmitterThatEmitsNothing) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeEDF(*context, {0.0F, 0.0F, 0.0F}));
    (void)makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}));

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightTableData{};
    table.build(*context, std::nullopt);

    expectConsistentSlots(scene, table);
    EXPECT_FALSE(scene.primitives[0].hasEDF());
    EXPECT_EQ(table.slots.primSlots[0], flux::LightTableData::invalidSlot);
    EXPECT_TRUE(scene.primitives[1].hasEDF());
    EXPECT_FLOAT_EQ(getPmf(table, table.slots.primSlots[1]), 1.0F);
}

TEST(LightTableTests, DropsEmittersBeforeOtherLightsAtTheCap) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const edf = makeEDF(*context, {1.0F, 1.0F, 1.0F});
    (void)makePrimitive(*context, mesh, edf);
    makePointLight(*context);
    (void)makePrimitive(*context, mesh, edf);
    (void)makePrimitive(*context, mesh, edf);

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightTableData{};
    table.build(*context, 1.0F, 3);

    // The point light and the environment map keep their slots; one emitter fits.
    expectConsistentSlots(scene, table);
    ASSERT_EQ(table.slots.handles.size(), 3);
    EXPECT_NE(
        std::ranges::find(
            table.slots.handles, flux::LightHandle{.type = flux::LightType::Point, .index = 0}
        ),
        table.slots.handles.end()
    );
    EXPECT_NE(table.slots.envMapSlot, flux::LightTableData::invalidSlot);
    for (std::uint32_t slot = 0; slot < 3; ++slot)
        EXPECT_GT(getPmf(table, slot), 0.0F);
}

TEST(LightTableTests, DropsPointLightsPastTheCap) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}));
    makePointLight(*context);
    makePointLight(*context);

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightTableData{};
    table.build(*context, 1.0F, 2);

    expectConsistentSlots(scene, table);
    EXPECT_EQ(table.lights.points.size(), 2);
    EXPECT_EQ(table.slots.handles.size(), 2);
    EXPECT_EQ(table.slots.envMapSlot, 0);
    EXPECT_EQ(table.slots.primSlots[0], flux::LightTableData::invalidSlot);
}

TEST(LightTableTests, AssignsNoSlotWithAZeroCap) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}));
    makePointLight(*context);

    auto table = flux::LightTableData{};
    table.build(*context, 1.0F, 0);

    EXPECT_TRUE(table.slots.handles.empty());
    EXPECT_TRUE(table.slots.cdf.empty());
    EXPECT_EQ(table.slots.envMapSlot, flux::LightTableData::invalidSlot);
    EXPECT_EQ(table.slots.primSlots[0], flux::LightTableData::invalidSlot);
    EXPECT_EQ(getPmf(table, 0), 0.0F);
}

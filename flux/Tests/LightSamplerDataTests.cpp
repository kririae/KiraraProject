#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "TestUtils.h"
#include "flux/Sampling/LightDistribution.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Scene/LightSamplerData.h"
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

[[nodiscard]] flux::Ref<flux::EDF>
makeShaderEDF(flux::Context &context, std::optional<flux::Spectrum> const &constantRadiance) {
    return context.create<flux::ShaderEDF>(
        flux::ShaderAssetSpec{.source = "a"}, std::vector<std::uint32_t>{}, constantRadiance
    );
}

[[nodiscard]] std::array<float, 12> scaled(flux::Vec3f s) {
    return {
        s.x(), 0.0F, 0.0F, 0.0F, 0.0F, s.y(), 0.0F, 0.0F, 0.0F, 0.0F, s.z(), 0.0F,
    };
}

flux::Ref<flux::PointLight>
makePointLight(flux::Context &context, flux::Spectrum const &intensity = {1.0F, 1.0F, 1.0F}) {
    kira::Properties properties;
    properties.set("position", flux::Vec3f{0.0F, 0.0F, 1.0F});
    properties.set("intensity", intensity);
    return context.create<flux::PointLight>(properties);
}

[[nodiscard]] float getPmf(flux::LightSamplerData const &table, std::uint32_t slot) {
    return table.getLightSampler(flux::LightSamplerType::Power).storage.power.pmf({}, {}, slot);
}

/// Checks that the slot maps and handles name each other for every primitive.
void expectConsistentSlots(flux::SceneTableData const &scene, flux::LightSamplerData const &table) {
    ASSERT_EQ(table.slots.primSlots.size(), scene.primitives.size());
    ASSERT_EQ(table.lights.primVolumeScales.size(), scene.primitives.size());

    // A primitive with a slot has an EDF, and its handle names it.
    for (std::uint32_t index = 0; index < scene.primitives.size(); ++index) {
        auto const slot = table.slots.primSlots[index];
        if (!flux::any(scene.primRayVisibility[index]))
            EXPECT_EQ(slot, flux::LightSamplerData::invalidSlot);
        if (slot == flux::LightSamplerData::invalidSlot)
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

TEST(LightSamplerDataTests, BuildsEmptyTablesFromAnEmptyContext) {
    auto const context = flux::Context::create();

    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, std::nullopt);

    EXPECT_TRUE(table.lights.points.empty());
    EXPECT_TRUE(table.lights.primVolumeScales.empty());
    EXPECT_TRUE(table.slots.handles.empty());
    EXPECT_TRUE(table.slots.cdf.empty());
    EXPECT_TRUE(table.slots.primSlots.empty());
    EXPECT_EQ(table.slots.envMapSlot, flux::LightSamplerData::invalidSlot);
}

TEST(LightSamplerDataTests, GivesASlotToAShaderEDFUnlessItIsKnownToEmitNothing) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeShaderEDF(*context, std::nullopt));
    (void)makePrimitive(*context, mesh, makeEDF(*context, {2.0F, 2.0F, 2.0F}));
    (void)makePrimitive(*context, mesh, makeShaderEDF(*context, flux::Spectrum{}));

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, std::nullopt);

    expectConsistentSlots(scene, table);
    EXPECT_NEAR(getPmf(table, table.slots.primSlots[0]), 0.5F, 1.0e-6F);
    EXPECT_NEAR(getPmf(table, table.slots.primSlots[1]), 0.5F, 1.0e-6F);
    auto const &tree = table.slots.tree;
    EXPECT_TRUE(tree.nodes[tree.leaves[table.slots.primSlots[0]]].lightBounds.twoSided);
    EXPECT_FALSE(tree.nodes[tree.leaves[table.slots.primSlots[1]]].lightBounds.twoSided);
    EXPECT_EQ(table.slots.primSlots[2], flux::LightSamplerData::invalidSlot);
    EXPECT_FALSE(scene.primitives[2].hasEDF());
}

TEST(LightSamplerDataTests, KeepsEmitterIndicesWhenAnEmitterIsHidden) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const edf = makeEDF(*context, {1.0F, 1.0F, 1.0F});
    auto const first = makePrimitive(*context, mesh, edf);
    first->setRayVisibility(flux::RayVisibility::Secondary);
    makePrimitive(*context, mesh, edf)->setRayVisibility(flux::RayVisibility::Camera);
    makePrimitive(*context, mesh, edf)->setRayVisibility(flux::RayVisibility::None);
    auto const last = makePrimitive(*context, mesh, edf);
    last->setTransform(scaled(flux::Vec3f{1.0F, 1.0F, 4.0F}));

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, std::nullopt);

    ASSERT_EQ(scene.primitives.size(), 4);
    EXPECT_TRUE(scene.primitives[1].hasEDF());
    ASSERT_EQ(scene.primRayVisibility[2], flux::RayVisibility::None);
    expectConsistentSlots(scene, table);
    EXPECT_NE(table.slots.primSlots[0], flux::LightSamplerData::invalidSlot);
    EXPECT_EQ(table.slots.primSlots[1], flux::LightSamplerData::invalidSlot);
    EXPECT_EQ(table.slots.primSlots[2], flux::LightSamplerData::invalidSlot);
    EXPECT_NE(table.slots.primSlots[3], flux::LightSamplerData::invalidSlot);

    // The three coordinate planes scale by 1, 4 and 4. The mean area scale is 3.
    EXPECT_FLOAT_EQ(getPmf(table, table.slots.primSlots[0]), 0.25F);

    EXPECT_FLOAT_EQ(table.lights.primVolumeScales[0], 1.0F);
    EXPECT_FLOAT_EQ(table.lights.primVolumeScales[1], 0.0F);
    EXPECT_FLOAT_EQ(table.lights.primVolumeScales[2], 0.0F);
    EXPECT_FLOAT_EQ(table.lights.primVolumeScales[3], 4.0F);

    auto const geometryIndex = context->getIndex<flux::Geometry>(mesh->getContextId());
    ASSERT_LT(geometryIndex, scene.geomSamplingMask.size());
    EXPECT_TRUE(scene.geomSamplingMask[geometryIndex]);
    last->setRayVisibility(flux::RayVisibility::None);
    scene.build(*context);
    EXPECT_TRUE(scene.geomSamplingMask[geometryIndex]);
    first->setRayVisibility(flux::RayVisibility::Camera);
    scene.build(*context);
    EXPECT_FALSE(scene.geomSamplingMask[geometryIndex]);
}

TEST(LightSamplerDataTests, RebuildingMatchesABuildFromScratch) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const edf = makeEDF(*context, {1.0F, 1.0F, 1.0F});
    (void)makePrimitive(*context, mesh, edf);
    auto const hidden = makePrimitive(*context, mesh, edf);
    (void)makePrimitive(*context, mesh, edf);
    makePointLight(*context);

    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, 1.0F);

    hidden->setRayVisibility(flux::RayVisibility::None);
    table.build(*context, 1.0F, std::nullopt);
    auto scene = flux::SceneTableData{};
    scene.build(*context);

    auto fresh = flux::LightSamplerData{};
    fresh.build(*context, 1.0F, std::nullopt);

    expectConsistentSlots(scene, table);
    EXPECT_EQ(table.lights.points.size(), fresh.lights.points.size());
    EXPECT_EQ(table.lights.primVolumeScales, fresh.lights.primVolumeScales);
    EXPECT_EQ(table.slots.handles, fresh.slots.handles);
    EXPECT_EQ(table.slots.cdf, fresh.slots.cdf);
    EXPECT_EQ(table.slots.primSlots, fresh.slots.primSlots);
    EXPECT_EQ(table.slots.envMapSlot, flux::LightSamplerData::invalidSlot);
    EXPECT_EQ(table.slots.firstBoundedSlot, fresh.slots.firstBoundedSlot);
    EXPECT_EQ(table.slots.infLightCDF, fresh.slots.infLightCDF);
    EXPECT_EQ(table.slots.tree.parents, fresh.slots.tree.parents);
    EXPECT_EQ(table.slots.tree.leaves, fresh.slots.tree.leaves);
    EXPECT_EQ(table.slots.tree.nodes, fresh.slots.tree.nodes);
}

TEST(LightSamplerDataTests, GivesTheInfiniteLightsTheSlotsBeforeTheTree) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}));
    (void)makePointLight(*context);

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, 1.0F);

    expectConsistentSlots(scene, table);
    EXPECT_EQ(table.slots.envMapSlot, 0);
    EXPECT_EQ(table.slots.firstBoundedSlot, 1);
    EXPECT_EQ(table.slots.tree.leaves.size(), 2);
    EXPECT_EQ(table.slots.infLightCDF, (std::vector<float>{1.0F}));
}

TEST(LightSamplerDataTests, GivesTheEnvironmentAllSamplesWhenTheOnlyPointLightIsBlack) {
    auto context = flux::Context::create();
    (void)makePointLight(*context, {0.0F, 0.0F, 0.0F});

    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, 1.0F);

    auto const sampler{table.getLightSampler(flux::LightSamplerType::Tree)};
    EXPECT_EQ(sampler.pmf({}, {.type = flux::LightType::EnvMap}), 1.0F);
}

TEST(LightSamplerDataTests, TreeSamplerSelectsEachLightWithItsPMF) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)context->create<flux::DistantLight>(kira::Properties{});
    auto const edf = makeEDF(*context, {74.0F, 74.0F, 74.0F});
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

    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, 4.0F);
    auto const sampler = table.getLightSampler(flux::LightSamplerType::Tree);

    auto const lights = std::array{
        flux::LightHandle{.type = flux::LightType::EnvMap, .index = 0},
        flux::LightHandle{.type = flux::LightType::Distant, .index = 0},
        flux::LightHandle{.type = flux::LightType::Primitive, .index = 0},
        flux::LightHandle{.type = flux::LightType::Primitive, .index = 1},
    };
    auto const ctx = flux::LightSamplingContext{.position = {0.25F, 0.25F, 1.0F}};
    auto const [sky, sun, first, second] = lights;
    float sunPmf{};
    constexpr std::uint32_t numSamples = 1U << 24U;
    std::array<double, lights.size()> counts{};
    for (std::uint32_t index = 0; index < numSamples; ++index) {
        auto const selected = sampler.sample(ctx, static_cast<float>(index) * 0x1p-24F);
        auto const light = std::ranges::find(lights, selected.light) - lights.begin();
        ASSERT_LT(light, lights.size());
        counts[light] += 1.0;
        if (selected.light == sun)
            sunPmf = selected.pmf;
    }

    for (std::size_t light = 0; light < lights.size(); ++light) {
        float const pmf{lights[light] == sun ? sunPmf : sampler.pmf(ctx, lights[light])};
        EXPECT_NEAR(counts[light], pmf * numSamples, 8.0) << light;
    }

    float const treeProb{sampler.pmf(ctx, first) + sampler.pmf(ctx, second)};
    EXPECT_FLOAT_EQ(treeProb + sampler.pmf(ctx, sky) + sunPmf, 1.0F);
    EXPECT_FLOAT_EQ(sampler.pmf(ctx, sky), 1.0F / 7.0F);
    EXPECT_FLOAT_EQ(sunPmf, 1.0F / 7.0F);

    auto const far = flux::LightSamplingContext{.position = {6.0F, 1.0F, 20.0F}};
    EXPECT_FLOAT_EQ(sampler.pmf(far, first) + sampler.pmf(far, second), 0.5F);
    auto const behind = flux::LightSamplingContext{.position = {6.0F, 1.0F, -20.0F}};
    auto const selected{sampler.sample(behind, 0.75F)};
    EXPECT_EQ(selected.light, sun);
    EXPECT_EQ(sampler.pmf(behind, sky) + selected.pmf, 1.0F);

    auto larger = flux::LightSamplerData{};
    larger.build(*context, 64.0F, 4.0F);
    auto const other{larger.getLightSampler(flux::LightSamplerType::Tree)};
    for (auto const light : {sky, first, second})
        EXPECT_EQ(other.pmf(ctx, light), sampler.pmf(ctx, light));
}

TEST(LightSamplerDataTests, BoundsEachLightInWorldSpace) {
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

    auto const faces = context->create<flux::TriangleMesh>(flux::TriangleMesh::Data{
        .vertices = flux::test::sharedBuffer(
            flux::Vec3f{0.0F, 0.0F, 0.0F}, flux::Vec3f{1.0F, 0.0F, 0.0F},
            flux::Vec3f{0.0F, 1.0F, 0.0F}, flux::Vec3f{0.0F, 0.0F, 1.0F},
            flux::Vec3f{2.0F, 0.0F, 0.0F}
        ),
        .triangles = flux::test::sharedBuffer(
            flux::Vec3u{0, 1, 2}, flux::Vec3u{0, 2, 3}, flux::Vec3u{0, 1, 4}
        ),
    });
    makePrimitive(*context, faces, makeEDF(*context, {1.0F, 1.0F, 1.0F}))
        ->setTransform(scaled(flux::Vec3f{1.0F, 1.0F, -1.0F}));

    (void)makePointLight(*context);

    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, std::nullopt);
    auto const &tree = table.slots.tree;
    ASSERT_EQ(table.slots.firstBoundedSlot, 0);

    auto const &emitter = tree.nodes[tree.leaves[table.slots.primSlots[0]]].lightBounds;
    EXPECT_EQ(emitter.bounds.lower, (flux::Vec3f{2.0F, 4.0F, 5.0F}));
    EXPECT_EQ(emitter.bounds.upper, (flux::Vec3f{4.0F, 6.0F, 5.0F}));
    EXPECT_EQ(emitter.normalBounds, flux::DirectionCone{});

    auto const &reflected = tree.nodes[tree.leaves[table.slots.primSlots[1]]].lightBounds;
    auto const expectedAxis = flux::Vec3f{1.0F, 0.0F, -1.0F} / std::sqrt(2.0F);
    EXPECT_LT((reflected.normalBounds.axis - expectedAxis).norm(), 1.0e-6F);
    EXPECT_FLOAT_EQ(reflected.normalBounds.cosTheta, 1.0F / std::sqrt(2.0F));

    ASSERT_EQ(table.slots.handles[0].type, flux::LightType::Point);
    auto const &point = tree.nodes[tree.leaves[0]].lightBounds;
    EXPECT_EQ(point.bounds.lower, (flux::Vec3f{0.0F, 0.0F, 1.0F}));
    EXPECT_EQ(point.bounds.upper, (flux::Vec3f{0.0F, 0.0F, 1.0F}));
    EXPECT_EQ(point.normalBounds, flux::DirectionCone{});
}

TEST(LightSamplerDataTests, TreeSamplerSelectsABlackEnvironmentMapAloneAsThePowerSamplerDoes) {
    auto context = flux::Context::create();

    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, 0.0F);

    auto const envMap = flux::LightHandle{.type = flux::LightType::EnvMap, .index = 0};
    auto const ctx = flux::LightSamplingContext{};
    for (auto const type : {flux::LightSamplerType::Power, flux::LightSamplerType::Tree}) {
        auto const sampler = table.getLightSampler(type);
        for (auto const u : {0.25F, 0.75F}) {
            auto const selected = sampler.sample(ctx, u);
            EXPECT_EQ(selected.light, envMap) << u;
            EXPECT_EQ(selected.pmf, 1.0F) << u;
        }
        EXPECT_EQ(sampler.pmf(ctx, envMap), 1.0F);
    }
}

TEST(LightSamplerDataTests, GivesNoSlotAndNoDeviceEDFToAnEmitterThatEmitsNothing) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeEDF(*context, {0.0F, 0.0F, 0.0F}));
    (void)makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}));

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, std::nullopt);

    expectConsistentSlots(scene, table);
    EXPECT_FALSE(scene.primitives[0].hasEDF());
    EXPECT_EQ(table.slots.primSlots[0], flux::LightSamplerData::invalidSlot);
    EXPECT_TRUE(scene.primitives[1].hasEDF());
    EXPECT_FLOAT_EQ(getPmf(table, table.slots.primSlots[1]), 1.0F);
}

TEST(LightSamplerDataTests, DropsEmittersBeforeOtherLightsAtTheCap) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const edf = makeEDF(*context, {1.0F, 1.0F, 1.0F});
    (void)makePrimitive(*context, mesh, edf);
    makePointLight(*context);
    (void)makePrimitive(*context, mesh, edf);
    (void)makePrimitive(*context, mesh, edf);

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, 1.0F, 3);

    // The point light and the environment map keep their slots; one emitter fits.
    expectConsistentSlots(scene, table);
    ASSERT_EQ(table.slots.handles.size(), 3);
    EXPECT_NE(
        std::ranges::find(
            table.slots.handles, flux::LightHandle{.type = flux::LightType::Point, .index = 0}
        ),
        table.slots.handles.end()
    );
    EXPECT_NE(table.slots.envMapSlot, flux::LightSamplerData::invalidSlot);
    for (std::uint32_t slot = 0; slot < 3; ++slot)
        EXPECT_GT(getPmf(table, slot), 0.0F);
}

TEST(LightSamplerDataTests, DropsPointLightsPastTheCap) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}));
    makePointLight(*context);
    makePointLight(*context);

    auto scene = flux::SceneTableData{};
    scene.build(*context);
    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, 1.0F, 2);

    expectConsistentSlots(scene, table);
    EXPECT_EQ(table.lights.points.size(), 2);
    EXPECT_EQ(table.slots.handles.size(), 2);
    EXPECT_EQ(table.slots.envMapSlot, 0);
    EXPECT_EQ(table.slots.primSlots[0], flux::LightSamplerData::invalidSlot);
}

TEST(LightSamplerDataTests, AssignsNoSlotWithAZeroCap) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    (void)makePrimitive(*context, mesh, makeEDF(*context, {1.0F, 1.0F, 1.0F}));
    makePointLight(*context);

    auto table = flux::LightSamplerData{};
    table.build(*context, 1.0F, 1.0F, 0);

    EXPECT_TRUE(table.slots.handles.empty());
    EXPECT_TRUE(table.slots.cdf.empty());
    EXPECT_EQ(table.slots.envMapSlot, flux::LightSamplerData::invalidSlot);
    EXPECT_EQ(table.slots.primSlots[0], flux::LightSamplerData::invalidSlot);
    EXPECT_EQ(getPmf(table, 0), 0.0F);
}

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#include "TestUtils.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/SceneTableData.h"
#include "flux/Scene/TriangleMesh.h"
#include "flux/Shading/EDF.h"

namespace {
using Transform = std::array<float, 12>;

constexpr Transform identity{
    1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,
};

[[nodiscard]] Transform translated(float x, float y, float z) {
    return {
        1.0F, 0.0F, 0.0F, x, 0.0F, 1.0F, 0.0F, y, 0.0F, 0.0F, 1.0F, z,
    };
}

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

[[nodiscard]] flux::Ref<flux::Primitive>
makePrimitive(flux::Context &context, flux::Ref<flux::TriangleMesh const> const &mesh) {
    kira::Properties properties;
    properties.set("geometry_ctx_id", static_cast<std::int64_t>(mesh->getContextId()));
    return context.create<flux::Primitive>(properties);
}

/// Compares the tables two builds produce.
void expectSameTables(flux::SceneTableData const &actual, flux::SceneTableData const &expected) {
    ASSERT_EQ(actual.primitives.size(), expected.primitives.size());
    ASSERT_EQ(actual.primRayVisibility, expected.primRayVisibility);
    EXPECT_EQ(actual.geomSamplingMask, expected.geomSamplingMask);
    for (std::size_t index = 0; index < actual.primitives.size(); ++index) {
        if (!flux::any(actual.primRayVisibility[index]))
            continue;
        EXPECT_EQ(actual.primTransforms[index], expected.primTransforms[index]);
        EXPECT_EQ(actual.primitives[index].geometryIndex, expected.primitives[index].geometryIndex);
        EXPECT_EQ(actual.primitives[index].bsdfIndex, expected.primitives[index].bsdfIndex);
        EXPECT_EQ(actual.primitives[index].edfIndex, expected.primitives[index].edfIndex);
    }
    EXPECT_EQ(actual.bsdfs.size(), expected.bsdfs.size());
    EXPECT_EQ(actual.edfs.size(), expected.edfs.size());
}
} // namespace

TEST(SceneTableTests, BuildsEmptyTablesFromAnEmptyContext) {
    auto const context = flux::Context::create();

    auto table = flux::SceneTableData{};
    table.build(*context);

    EXPECT_TRUE(table.primitives.empty());
    EXPECT_TRUE(table.primTransforms.empty());
    EXPECT_TRUE(table.primRayVisibility.empty());
    EXPECT_TRUE(table.geomSamplingMask.empty());
    EXPECT_TRUE(table.bsdfs.empty());
    EXPECT_TRUE(table.edfs.empty());
}

TEST(SceneTableTests, KeepsEveryPrimitiveIndexWhenOneIsHidden) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const first = makePrimitive(*context, mesh);
    auto const hidden = makePrimitive(*context, mesh);
    auto const third = makePrimitive(*context, mesh);
    first->setTransform(identity);
    third->setTransform(translated(1.0F, 2.0F, 3.0F));
    hidden->setRayVisibility(flux::RayVisibility::None);

    auto table = flux::SceneTableData{};
    table.build(*context);

    auto const limit = context->getIndexLimit<flux::Primitive>();
    ASSERT_EQ(table.primitives.size(), limit);
    ASSERT_EQ(table.primTransforms.size(), limit);
    ASSERT_EQ(table.primRayVisibility.size(), limit);
    auto const firstIndex = context->getIndex<flux::Primitive>(first->getContextId());
    auto const hiddenIndex = context->getIndex<flux::Primitive>(hidden->getContextId());
    auto const thirdIndex = context->getIndex<flux::Primitive>(third->getContextId());
    EXPECT_EQ(table.primRayVisibility[firstIndex], flux::RayVisibility::All);
    EXPECT_EQ(table.primRayVisibility[hiddenIndex], flux::RayVisibility::None);
    EXPECT_EQ(table.primRayVisibility[thirdIndex], flux::RayVisibility::All);
    EXPECT_EQ(table.primTransforms[firstIndex], identity);
    EXPECT_EQ(table.primTransforms[thirdIndex], translated(1.0F, 2.0F, 3.0F));
}

TEST(SceneTableTests, TakesGeometryIndicesFromTheContext) {
    auto context = flux::Context::create();
    auto const unused = context->create<flux::TriangleMesh>(triangle());
    auto const used = context->create<flux::TriangleMesh>(triangle());
    auto const primitive = makePrimitive(*context, used);

    auto table = flux::SceneTableData{};
    table.build(*context);

    // The unreferenced mesh still holds the first index.
    auto const unusedIndex = context->getIndex<flux::Geometry>(unused->getContextId());
    auto const usedIndex = context->getIndex<flux::Geometry>(used->getContextId());
    EXPECT_NE(unusedIndex, usedIndex);
    ASSERT_EQ(table.primitives.size(), 1);
    EXPECT_EQ(table.primitives[0].geometryIndex, usedIndex);
    EXPECT_FALSE(table.geomSamplingMask.at(unusedIndex));
    EXPECT_FALSE(table.geomSamplingMask.at(usedIndex));

    primitive->setEDF(context->create<flux::ConstantEDF>(kira::Properties{}));
    table.build(*context);
    EXPECT_FALSE(table.geomSamplingMask.at(unusedIndex));
    EXPECT_TRUE(table.geomSamplingMask.at(usedIndex));
}

TEST(SceneTableTests, RebuildingMatchesABuildFromScratch) {
    auto context = flux::Context::create();
    auto const mesh = context->create<flux::TriangleMesh>(triangle());
    auto const otherMesh = context->create<flux::TriangleMesh>(triangle());
    auto const first = makePrimitive(*context, mesh);
    auto const second = makePrimitive(*context, mesh);
    auto const third = makePrimitive(*context, otherMesh);

    auto table = flux::SceneTableData{};
    table.build(*context);

    auto const removed = context->getIndex<flux::Primitive>(first->getContextId());
    context->remove(first->getContextId());
    second->setRayVisibility(flux::RayVisibility::Camera);
    third->setTransform(translated(4.0F, 5.0F, 6.0F));
    table.build(*context);

    auto freshTable = flux::SceneTableData{};
    freshTable.build(*context);

    EXPECT_EQ(table.primRayVisibility[removed], flux::RayVisibility::None);
    expectSameTables(table, freshTable);
}

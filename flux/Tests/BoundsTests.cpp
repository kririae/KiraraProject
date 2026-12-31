#include <gtest/gtest.h>

#include "flux/Core/Bounds.h"

namespace {
[[nodiscard]] flux::Bounds3f makeUnitCube() {
    return {.lower = flux::Vec3f{0.0F}, .upper = flux::Vec3f{1.0F}};
}

[[nodiscard]] bool
hits(flux::Bounds3f const &bounds, flux::Vec3f const &origin, flux::Vec3f const &direction) {
    float minDistance{0.0F};
    float maxDistance{4.0F};
    return bounds.intersect(origin, direction, minDistance, maxDistance);
}
} // namespace

TEST(BoundsTests, ClipsARayParallelToAnAxis) {
    float minDistance{0.0F};
    float maxDistance{4.0F};
    ASSERT_TRUE(
        makeUnitCube().intersect({0.5F, 2.0F, 0.5F}, {0.0F, -1.0F, 0.0F}, minDistance, maxDistance)
    );
    EXPECT_FLOAT_EQ(minDistance, 1.0F);
    EXPECT_FLOAT_EQ(maxDistance, 2.0F);
}

TEST(BoundsTests, MissesABoxBesideARayParallelToAnAxis) {
    auto const cube = makeUnitCube();
    for (float const zero : {0.0F, -0.0F}) {
        flux::Vec3f const direction{zero, -1.0F, zero};
        EXPECT_FALSE(hits(cube, {-0.5F, 2.0F, 0.5F}, direction));
        EXPECT_FALSE(hits(cube, {1.5F, 2.0F, 0.5F}, direction));
        EXPECT_FALSE(hits(cube, {0.5F, 2.0F, -0.5F}, direction));
        EXPECT_FALSE(hits(cube, {0.5F, 2.0F, 1.5F}, direction));
    }
}

TEST(BoundsTests, MissesAnEmptyBox) {
    flux::Vec3f const origin{0.0F};
    EXPECT_FALSE(hits({}, origin, {0.0F, 0.0F, 1.0F}));
    EXPECT_FALSE(hits({}, origin, {0.0F, 0.0F, -1.0F}));
    EXPECT_FALSE(hits({}, origin, {0.6F, -0.8F, 0.0F}));
}

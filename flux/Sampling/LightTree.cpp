#include "flux/Sampling/LightTree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <cstddef>
#include <numbers>
#include <optional>

namespace flux {
namespace {
constexpr int numBuckets = 12;

struct BuildLight {
    LightBounds bounds;
    Vec3f centroid;
    std::uint32_t slot;
};

struct Split {
    float cost;
    std::size_t axis;
    std::size_t numBucketsBelow;
};

std::size_t findBucket(Bounds3f const &centroidBounds, Vec3f centroid, std::size_t axis) {
    auto const scaled =
        static_cast<int>(static_cast<float>(numBuckets) * centroidBounds.offset(centroid)[axis]);
    return static_cast<std::size_t>(std::clamp(scaled, 0, numBuckets - 1));
}

[[nodiscard]] LightBounds mergeBuckets(std::span<LightBounds const> buckets) {
    LightBounds merged;
    for (auto const &bucket : buckets)
        merged.extend(bucket);
    return merged;
}

[[nodiscard]] float computeDirectionMeasure(DirectionCone const &normalBounds) {
    constexpr auto pi = std::numbers::pi_v<float>;
    auto const cosTheta = std::clamp(normalBounds.cosTheta, -1.0F, 1.0F);
    auto const theta = std::acos(cosTheta);
    auto const spread = std::min(theta + std::acos(cosEmissionSpread), pi);
    auto const sinTheta = std::sqrt(1.0F - cosTheta * cosTheta);
    return 2.0F * pi * (1.0F - cosTheta) +
           pi / 2.0F *
               (2.0F * spread * sinTheta - std::cos(theta - 2.0F * spread) -
                2.0F * theta * sinTheta + cosTheta);
}

std::optional<Split> findCheapestSplitAlong(
    std::span<BuildLight const> lights, Bounds3f const &bounds, Bounds3f const &centroidBounds,
    std::size_t axis
) {
    std::array<LightBounds, numBuckets> buckets{};
    for (auto const &light : lights)
        buckets[findBucket(centroidBounds, light.centroid, axis)].extend(light.bounds);

    auto const computeCost = [](LightBounds const &side) {
        return side.power * computeDirectionMeasure(side.normalBounds) *
               side.bounds.getSurfaceArea();
    };
    auto const diagonal = bounds.getDiagonal();
    auto const aspect = diagonal.hmax() / diagonal[axis];
    std::optional<Split> cheapest;
    for (std::size_t numBelow = 1; numBelow < buckets.size(); ++numBelow) {
        auto const below = mergeBuckets(std::span{buckets}.first(numBelow));
        auto const above = mergeBuckets(std::span{buckets}.subspan(numBelow));
        if (below.power == 0.0F || above.power == 0.0F)
            continue;

        auto const cost = aspect * (computeCost(below) + computeCost(above));
        if (cost > 0.0F && (!cheapest || cost < cheapest->cost))
            cheapest = Split{.cost = cost, .axis = axis, .numBucketsBelow = numBelow};
    }
    return cheapest;
}

std::optional<Split> findCheapestSplit(
    std::span<BuildLight const> lights, Bounds3f const &bounds, Bounds3f const &centroidBounds
) {
    auto const extent = centroidBounds.getDiagonal();
    std::optional<Split> cheapest;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (!(extent[axis] > 0.0F))
            continue;
        auto const split = findCheapestSplitAlong(lights, bounds, centroidBounds, axis);
        if (split && (!cheapest || split->cost < cheapest->cost))
            cheapest = split;
    }
    return cheapest;
}

std::size_t partitionAtMedian(std::span<BuildLight> lights, Bounds3f const &centroidBounds) {
    auto const extent = centroidBounds.getDiagonal();
    std::size_t widest = 0;
    for (std::size_t axis = 1; axis < 3; ++axis)
        if (extent[axis] > extent[widest])
            widest = axis;

    auto const isLess = [widest](BuildLight const &a, BuildLight const &b) {
        return std::strong_order(a.centroid[widest], b.centroid[widest]) < 0;
    };
    auto const size = lights.size() / 2;
    std::nth_element(
        lights.begin(), lights.begin() + static_cast<std::ptrdiff_t>(size), lights.end(), isLess
    );
    return size;
}

/// \pre \p lights holds at least two lights.
std::size_t partitionLights(std::span<BuildLight> lights) {
    Bounds3f bounds;
    Bounds3f centroidBounds;
    for (auto const &light : lights) {
        bounds.extend(light.bounds.bounds);
        centroidBounds.extend(light.centroid);
    }

    if (auto const split = findCheapestSplit(lights, bounds, centroidBounds)) {
        auto const isBelow = [&](BuildLight const &light) {
            return findBucket(centroidBounds, light.centroid, split->axis) < split->numBucketsBelow;
        };
        auto const size = static_cast<std::size_t>(
            std::partition(lights.begin(), lights.end(), isBelow) - lights.begin()
        );
        if (size != 0 && size != lights.size())
            return size;
    }
    return partitionAtMedian(lights, centroidBounds);
}

std::vector<BuildLight> selectBuildLights(std::span<LightBounds const> lights) {
    auto const anyPositive =
        std::ranges::any_of(lights, [](auto const &light) { return light.power > 0.0F; });

    std::vector<BuildLight> selected;
    for (std::uint32_t slot = 0; slot < lights.size(); ++slot) {
        auto const &light = lights[slot];
        if (anyPositive && !(light.power > 0.0F))
            continue;
        auto bounds = light;
        if (!anyPositive)
            bounds.power = 1.0F;
        selected.push_back({.bounds = bounds, .centroid = light.bounds.getCenter(), .slot = slot});
    }
    return selected;
}
} // namespace

void LightBounds::extend(LightBounds const &lights) noexcept {
    if (lights.power == 0.0F)
        return;
    if (power == 0.0F) {
        *this = lights;
        return;
    }

    bounds.extend(lights.bounds);
    normalBounds.extend(lights.normalBounds);
    power += lights.power;
    twoSided = twoSided || lights.twoSided;
}

LightTreeData buildLightTree(std::span<LightBounds const> lights) {
    LightTreeData tree;
    tree.leaves.assign(lights.size(), LightTree::invalidNode);
    auto buildLights = selectBuildLights(lights);
    if (buildLights.empty())
        return tree;

    auto const numNodes = 2 * buildLights.size() - 1;
    tree.nodes.reserve(numNodes);
    tree.parents.reserve(numNodes);

    struct Range {
        std::size_t begin;
        std::size_t end;
        std::uint32_t parent;
    };
    std::vector<Range> stack{
        {.begin = 0, .end = buildLights.size(), .parent = LightTree::invalidNode}
    };
    while (!stack.empty()) {
        auto const range = stack.back();
        stack.pop_back();

        auto const index = static_cast<std::uint32_t>(tree.nodes.size());
        tree.parents.push_back(range.parent);
        if (range.parent != LightTree::invalidNode)
            tree.nodes[range.parent].childOrSlot = index;

        auto const part = std::span{buildLights}.subspan(range.begin, range.end - range.begin);
        if (part.size() == 1) {
            auto const &light = part.front();
            tree.nodes.push_back({
                .childOrSlot = LightTreeNode::leafBit | light.slot,
            });
            tree.leaves[light.slot] = index;
            continue;
        }

        tree.nodes.emplace_back();
        auto const middle = range.begin + partitionLights(part);
        stack.push_back({.begin = middle, .end = range.end, .parent = index});
        stack.push_back({.begin = range.begin, .end = middle, .parent = index});
    }

    // Leaves follow the partitioned lights. In reverse depth-first order each parent
    // finds its left child on top of the stack and its right child just below it.
    std::vector<LightBounds> bounds;
    for (auto i = tree.nodes.size(); i-- > 0;) {
        auto &node = tree.nodes[i];
        if (node.isLeaf()) {
            bounds.push_back(buildLights.back().bounds);
            buildLights.pop_back();
        } else {
            auto const left = bounds.back();
            bounds.pop_back();
            bounds.back().extend(left);
        }

        auto const &light = bounds.back();
        node.center = light.bounds.getCenter();
        node.squaredRadius = light.bounds.getDiagonal().norm2() * 0.25F;
        node.normalBounds = light.normalBounds;
        float const cosine{light.normalBounds.cosTheta};
        node.sinTheta = std::sqrt(std::max(1.0F - cosine * cosine, 0.0F));
        node.power = light.power;
        node.twoSided = light.twoSided;
    }
    return tree;
}
} // namespace flux

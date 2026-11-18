#include "flux/Sampling/LightTree.h"

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <optional>

namespace flux {
namespace {
constexpr int numBuckets = 12;

struct BuildLight {
    Bounds3f bounds;
    Vec3f centroid;
    float power;
    std::uint32_t slot;
};

struct Bucket {
    Bounds3f bounds;
    float power{};

public:
    void extend(Bucket const &bucket) noexcept {
        bounds.extend(bucket.bounds);
        power += bucket.power;
    }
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

[[nodiscard]] Bucket mergeBuckets(std::span<Bucket const> buckets) {
    Bucket merged;
    for (auto const &bucket : buckets)
        merged.extend(bucket);
    return merged;
}

/// \brief Returns the split along \p axis with the least positive cost, if one has a positive
/// cost.
///
/// The cost of a split is the power times the surface area of each side, summed, and scaled by
/// the longest extent of \p bounds over its extent along \p axis.
std::optional<Split> findCheapestSplitAlong(
    std::span<BuildLight const> lights, Bounds3f const &bounds, Bounds3f const &centroidBounds,
    std::size_t axis
) {
    std::array<Bucket, numBuckets> buckets{};
    for (auto const &light : lights) {
        buckets[findBucket(centroidBounds, light.centroid, axis)].extend(
            {.bounds = light.bounds, .power = light.power}
        );
    }

    auto const diagonal = bounds.getDiagonal();
    auto const aspect = diagonal.hmax() / diagonal[axis];
    std::optional<Split> cheapest;
    for (std::size_t numBelow = 1; numBelow < buckets.size(); ++numBelow) {
        auto const below = mergeBuckets(std::span{buckets}.first(numBelow));
        auto const above = mergeBuckets(std::span{buckets}.subspan(numBelow));
        auto const cost = aspect * (below.power * below.bounds.getSurfaceArea() +
                                    above.power * above.bounds.getSurfaceArea());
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
        bounds.extend(light.bounds);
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
        selected.push_back({
            .bounds = light.bounds,
            .centroid = light.bounds.getCenter(),
            .power = anyPositive ? light.power : 1.0F,
            .slot = slot,
        });
    }
    return selected;
}
} // namespace

LightTreeData buildLightTree(std::span<LightBounds const> lights) {
    LightTreeData tree;
    tree.leaves.assign(lights.size(), LightTree::invalidNode);
    auto buildLights = selectBuildLights(lights);
    if (buildLights.empty())
        return tree;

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
                .bounds = light.bounds,
                .power = light.power,
                .childOrSlot = light.slot,
                .isLeaf = true,
            });
            tree.leaves[light.slot] = index;
            continue;
        }

        tree.nodes.emplace_back();
        auto const middle = range.begin + partitionLights(part);
        stack.push_back({.begin = middle, .end = range.end, .parent = index});
        stack.push_back({.begin = range.begin, .end = middle, .parent = index});
    }

    // A node follows its parent, so a pass in reverse completes each node before its parent.
    for (auto node = tree.nodes.size() - 1; node > 0; --node) {
        auto &parent = tree.nodes[tree.parents[node]];
        parent.bounds.extend(tree.nodes[node].bounds);
        parent.power += tree.nodes[node].power;
    }
    return tree;
}
} // namespace flux

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "flux/Core/Bounds.h"
#include "flux/Core/Math.h"
#include "flux/Sampling/LightDistribution.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Cosine of the largest angle between a normal of a light and a direction it emits to.
inline constexpr float cosEmissionSpread = 0.0F;

/// \brief The world box, the normals, and the power of a set of lights.
struct LightBounds {
    Bounds3f bounds;
    /// Cone that holds the world normals of the lights.
    DirectionCone normalBounds;
    float power{};
    bool twoSided{};

public:
    [[nodiscard]] bool operator==(LightBounds const &) const = default;

    void extend(LightBounds const &lights) noexcept;
};

/// \brief One node of a light tree, over the lights below it.
///
/// Nodes are in depth-first order: the left child of an interior node is the next node.
struct alignas(16) LightTreeNode {
    static constexpr std::uint32_t leafBit = 1U << 31U;

    Vec3f center{};
    float squaredRadius{};
    DirectionCone normalBounds{};
    float sinTheta{};
    float power{};
    std::uint32_t twoSided{};
    /// Right child of an interior node, or \c leafBit with the slot of the light of a leaf.
    std::uint32_t childOrSlot{};

public:
    [[nodiscard]] bool operator==(LightTreeNode const &) const = default;

    [[nodiscard]] KIRA_HOST_DEVICE bool isLeaf() const noexcept {
        return (childOrSlot & leafBit) != 0;
    }

    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t getRightChild() const noexcept {
        return childOrSlot;
    }

    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t getSlot() const noexcept {
        return childOrSlot & ~leafBit;
    }

    /// \pre On the GPU, the node resides in global memory.
    [[nodiscard]] KIRA_HOST_DEVICE float importance(Vec3f position, Vec3f normal) const noexcept {
#if defined(__CUDA_ARCH__)
        uint4 rows[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            auto &row = rows[i];
            auto const *address = reinterpret_cast<unsigned char const *>(this) + i * sizeof(row);
            asm("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(row.x), "=r"(row.y), "=r"(row.z), "=r"(row.w)
                : "l"(address)
                : "memory");
        }
        LightTreeNode node;
        static_assert(sizeof(node) == sizeof(rows));
        memcpy(&node, rows, sizeof(node));
        return node.computeImportance(position, normal);
#else
        return computeImportance(position, normal);
#endif
    }

private:
    [[nodiscard]] KIRA_HOST_DEVICE float
    computeImportance(Vec3f position, Vec3f normal) const noexcept {
        auto const squaredDistance = (position - center).norm2();
        if (squaredDistance <= squaredRadius)
            return power / squaredRadius;

        auto const fromLight = (position - center) / std::sqrt(squaredDistance);
        auto const squaredSinBox = squaredRadius / squaredDistance;
        auto const boxAngle = Vec2f{std::sqrt(1.0F - squaredSinBox), std::sqrt(squaredSinBox)};
        auto cosEmit = 1.0F;
        if (normalBounds.cosTheta > -1.0F) {
            auto cosToAxis = normalBounds.axis.dot(fromLight);
            if (twoSided)
                cosToAxis = std::abs(cosToAxis);
            auto const emitAngle = subtractAngles(
                subtractAngles(makeAngle(cosToAxis), Vec2f{normalBounds.cosTheta, sinTheta}),
                boxAngle
            );
            if (emitAngle.x() <= cosEmissionSpread)
                return 0.0F;
            cosEmit = emitAngle.x();
        }

        auto const importance = power * cosEmit / squaredDistance;
        if (!(normal.norm2() > 0.0F))
            return importance;
        auto const receiveAngle =
            subtractAngles(makeAngle(std::abs(fromLight.dot(normal))), boxAngle);
        return importance * std::max(receiveAngle.x(), 0.0F);
    }

    [[nodiscard]] KIRA_HOST_DEVICE static Vec2f makeAngle(float cosine) noexcept {
        return {cosine, std::sqrt(std::max(1.0F - cosine * cosine, 0.0F))};
    }

    [[nodiscard]] KIRA_HOST_DEVICE static Vec2f subtractAngles(Vec2f a, Vec2f b) noexcept {
        if (a.x() > b.x())
            return {1.0F, 0.0F};
        return {a.x() * b.x() + a.y() * b.y(), a.y() * b.x() - a.x() * b.y()};
    }
};

/// \brief Selects lights by their importance at a position, through a binary tree over their
/// boxes.
///
/// A slot is the position of a light in the input of \c buildLightTree. The probability of a
/// light is the product of the probabilities of the choices on the path from the root to its
/// leaf.
struct LightTree {
    static constexpr std::uint32_t invalidSlot = LightDistribution::invalidSlot;
    static constexpr std::uint32_t invalidNode = std::numeric_limits<std::uint32_t>::max();

    LightTreeNode const *nodes{};
    /// Parent of each node, or \c invalidNode for the root.
    std::uint32_t const *parents{};
    /// Leaf of each slot, or \c invalidNode for a light that takes no part.
    std::uint32_t const *leaves{};
    std::uint32_t numNodes{};
    std::uint32_t numLights{};

public:
    /// \pre \p u is in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t
    sample(Vec3f position, Vec3f normal, float u, float &pmfValue) const noexcept {
        pmfValue = 0.0F;
        if (numNodes == 0)
            return invalidSlot;

        constexpr float belowOne{0x1.fffffep-1F};
        std::uint32_t node = 0;
        auto prob = 1.0F;
        while (!nodes[node].isLeaf()) {
            auto const children = computeChildProbs(position, normal, node);
            if (children.left == 0.0F && children.right == 0.0F)
                return invalidSlot;

            if (u < children.left) {
                u = std::min(u / children.left, belowOne);
                prob *= children.left;
                node += 1;
            } else {
                u = std::min((u - children.left) / children.right, belowOne);
                prob *= children.right;
                node = nodes[node].getRightChild();
            }
        }
        pmfValue = prob;
        return nodes[node].getSlot();
    }

    [[nodiscard]] KIRA_HOST_DEVICE float
    pmf(Vec3f position, Vec3f normal, std::uint32_t slot) const noexcept {
        if (slot >= numLights)
            return 0.0F;
        auto node = leaves[slot];
        if (node == invalidNode)
            return 0.0F;

        auto prob = 1.0F;
        for (auto parent = parents[node]; parent != invalidNode; parent = parents[node]) {
            auto const children = computeChildProbs(position, normal, parent);
            prob *= node == parent + 1 ? children.left : children.right;
            node = parent;
        }
        return prob;
    }

private:
    struct ChildProbs {
        float left;
        float right;
    };

    [[nodiscard]] KIRA_HOST_DEVICE ChildProbs
    computeChildProbs(Vec3f position, Vec3f normal, std::uint32_t node) const noexcept {
        auto const leftImportance = nodes[node + 1].importance(position, normal);
        auto const rightImportance =
            nodes[nodes[node].getRightChild()].importance(position, normal);
        if (leftImportance == rightImportance) {
            auto const half = leftImportance == 0.0F ? 0.0F : 0.5F;
            return {.left = half, .right = half};
        }
        auto const left = 1.0F / (1.0F + rightImportance / leftImportance);
        return {.left = left, .right = 1.0F - left};
    }
};

/// \brief Host arrays of a light tree.
struct LightTreeData {
    std::vector<LightTreeNode> nodes;
    /// Parent of each node, or \c LightTree::invalidNode for the root.
    std::vector<std::uint32_t> parents;
    /// Leaf of each slot, or \c LightTree::invalidNode for a light that takes no part.
    std::vector<std::uint32_t> leaves;
};

/// \pre \p lights contains at most \c LightDistribution::maxLightCount elements.
[[nodiscard]] LightTreeData buildLightTree(std::span<LightBounds const> lights);

static_assert(sizeof(LightTreeNode) == 48);
static_assert(std::is_standard_layout_v<LightTreeNode>);
static_assert(std::is_trivially_copyable_v<LightTreeNode>);
static_assert(std::is_standard_layout_v<LightTree>);
static_assert(std::is_trivially_copyable_v<LightTree>);
} // namespace flux

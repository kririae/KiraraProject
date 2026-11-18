#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "flux/Core/Bounds.h"
#include "flux/Core/Math.h"
#include "flux/Sampling/LightPowerDistribution.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief The world box and the power of one light, from which \c buildLightTree builds a tree.
struct LightBounds {
    Bounds3f bounds;
    float power{};
};

/// \brief One node of a light tree, over the lights below it.
///
/// Nodes are in depth-first order: the left child of an interior node is the next node.
struct LightTreeNode {
    /// Union of the boxes of the lights below.
    Bounds3f bounds;
    /// Sum of the powers of the lights below.
    float power{};
    /// Right child of an interior node, or the slot of the light of a leaf.
    std::uint32_t childOrSlot{};
    bool isLeaf{};

public:
    [[nodiscard]] bool operator==(LightTreeNode const &) const = default;

    /// \brief Returns the power over the squared distance from \p position to the center, which
    /// is bounded below by the squared half diagonal.
    [[nodiscard]] KIRA_HOST_DEVICE float importance(Vec3f position) const noexcept {
        auto const squaredDistance = (position - bounds.getCenter()).norm2();
        auto const squaredHalfDiagonal = bounds.getDiagonal().norm2() * 0.25F;
        return power / std::max(squaredDistance, squaredHalfDiagonal);
    }
};

/// \brief Selects lights by their importance at a position, through a binary tree over their
/// boxes.
///
/// A slot is the position of a light in the input of \c buildLightTree. The probability of a
/// light is the product of the probabilities of the choices on the path from the root to its
/// leaf.
struct LightTree {
    static constexpr std::uint32_t invalidSlot = LightPowerDistribution::invalidSlot;
    static constexpr std::uint32_t invalidNode = std::numeric_limits<std::uint32_t>::max();

    LightTreeNode const *nodes{};
    /// Parent of each node, or \c invalidNode for the root.
    std::uint32_t const *parents{};
    /// Leaf of each slot, or \c invalidNode for a light that takes no part.
    std::uint32_t const *leaves{};
    std::uint32_t numNodes{};
    std::uint32_t numLights{};

public:
    /// \brief Selects one light by its importance at \p position.
    ///
    /// An empty tree returns an invalid selection.
    ///
    /// Each choice consumes bits of \p u. A light whose probability falls below the step of the
    /// bits left may never be selected, while \c pmf returns it.
    /// \pre \p u is in \f$[0,1)\f$.
    [[nodiscard]] KIRA_HOST_DEVICE std::uint32_t
    sample(Vec3f position, float u, float &pmfValue) const noexcept {
        if (numNodes == 0) {
            pmfValue = 0.0F;
            return invalidSlot;
        }

        auto const belowOne = std::nextafter(1.0F, 0.0F);
        std::uint32_t node = 0;
        pmfValue = 1.0F;
        while (!nodes[node].isLeaf) {
            auto const left = computeLeftProbability(position, node);
            if (u < left) {
                u = std::min(u / left, belowOne);
                pmfValue *= left;
                node += 1;
            } else {
                u = std::min((u - left) / (1.0F - left), belowOne);
                pmfValue *= 1.0F - left;
                node = nodes[node].childOrSlot;
            }
        }
        return nodes[node].childOrSlot;
    }

    /// \brief Returns the selection probability of \p slot at \p position.
    ///
    /// Returns zero when \p slot is outside the tree or takes no part.
    [[nodiscard]] KIRA_HOST_DEVICE float pmf(Vec3f position, std::uint32_t slot) const noexcept {
        if (slot >= numLights)
            return 0.0F;
        auto node = leaves[slot];
        if (node == invalidNode)
            return 0.0F;

        auto probability = 1.0F;
        for (auto parent = parents[node]; parent != invalidNode; parent = parents[node]) {
            auto const left = computeLeftProbability(position, parent);
            probability *= node == parent + 1 ? left : 1.0F - left;
            node = parent;
        }
        return probability;
    }

private:
    /// \brief Returns the probability that a selection at \p position takes the left child of
    /// the interior node \p node, in proportion to the importances of the two children.
    ///
    /// It is one half where the importances are equal, which includes both zero and both
    /// infinite.
    [[nodiscard]] KIRA_HOST_DEVICE float
    computeLeftProbability(Vec3f position, std::uint32_t node) const noexcept {
        auto const leftImportance = nodes[node + 1].importance(position);
        auto const rightImportance = nodes[nodes[node].childOrSlot].importance(position);
        if (leftImportance == rightImportance)
            return 0.5F;
        return 1.0F / (1.0F + rightImportance / leftImportance);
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

/// \pre \p lights contains at most \c LightPowerDistribution::maxLightCount elements.
[[nodiscard]] LightTreeData buildLightTree(std::span<LightBounds const> lights);

static_assert(std::is_standard_layout_v<LightTreeNode>);
static_assert(std::is_trivially_copyable_v<LightTreeNode>);
static_assert(std::is_standard_layout_v<LightTree>);
static_assert(std::is_trivially_copyable_v<LightTree>);
} // namespace flux

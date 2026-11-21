#pragma once

#include <cstdint>

#include "flux/Scene/Geometry.h"
#include "flux/Shading/Interaction.h"

namespace flux::test {
struct IntersectOutput {
    std::uint32_t hit{};
    SurfaceInteraction surface{};
    float distance{};
};

struct CandidateModeOutput {
    std::uint32_t candidateCount{};
    std::uint32_t hadNonTriangleCandidate{};
    std::uint32_t sawTargetCandidate{};
    PreliminaryIntersection candidateIntersection{};
    std::uint32_t hasCommitted{};
    std::uint32_t committedInstanceId{};
    PreliminaryIntersection committedIntersection{};
};
} // namespace flux::test

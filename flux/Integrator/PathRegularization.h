#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "flux/Shading/BSDF.h"

namespace flux {
/// \brief Limits the sharpness of glossy lobes after low-density scattering events.
class PathRegularization {
    float minBSDFPdf_{std::numeric_limits<float>::infinity()};

public:
    KIRA_HOST_DEVICE void update(BSDFSample const &sample) noexcept {
        if (!sample.isDelta())
            minBSDFPdf_ = std::min(minBSDFPdf_, sample.pdf);
    }

    [[nodiscard]] KIRA_HOST_DEVICE float
    computeMinMicrofacetAlpha(float filterGlossy) const noexcept {
        return minBSDFPdf_ < filterGlossy ? std::sqrt(1.0F - minBSDFPdf_ / filterGlossy) * 0.5F
                                          : 0.0F;
    }
};
} // namespace flux

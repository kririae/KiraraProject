#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "flux/Core/Object.h"
#include "flux/Scene/Primitive.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"

namespace flux {
class Context;

/// \brief Host scene tables built from a Context.
///
/// Context assigns a shared index to each primitive, its transform and its ray
/// visibility. An unused index has visibility None. Only read the primitive and
/// transform when the mask is nonzero.
struct SceneTableData final : private Noncopyable {
    std::vector<Primitive::Impl> primitives;
    std::vector<std::array<float, 12>> primTransforms;
    std::vector<RayVisibility> primRayVisibility;

    /// Prepare sampling data at a geometry index if any instance is a direct light candidate.
    std::vector<bool> geomSamplingMask;

    /// BSDFs indexed by the indices assigned by Context. An unused index holds the
    /// empty BSDF.
    std::vector<BSDF::Impl> bsdfs;

    /// EDFs indexed by the indices assigned by Context. An unused index holds the
    /// empty EDF.
    std::vector<EDF::Impl> edfs;

public:
    /// \brief Rebuilds every table from \p context.
    void build(Context const &context);

    void clear() noexcept;
};
} // namespace flux

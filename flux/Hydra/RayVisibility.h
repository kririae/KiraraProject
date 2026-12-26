#pragma once

#include <pxr/imaging/hd/sceneDelegate.h>

#include "flux/Core/Ray.h"

/// \brief Returns the ray visibility of area light \p id, which Karma's light parameter
/// \c inputs:karma:light:renderlightgeo gives.
[[nodiscard]] flux::RayVisibility
HdFLuxGetLightRayVisibility(pxr::HdSceneDelegate &sceneDelegate, pxr::SdfPath const &id);

/// \brief Returns the ray visibility of mesh \p id, which Karma's primvar
/// \c karma:object:rendervisibility gives.
///
/// An unknown value warns, and gives \c All.
[[nodiscard]] flux::RayVisibility
HdFLuxGetMeshRayVisibility(pxr::HdSceneDelegate &sceneDelegate, pxr::SdfPath const &id);

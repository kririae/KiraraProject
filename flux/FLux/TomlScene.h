#pragma once

#include <cstdint>
#include <filesystem>

#include "flux/Core/Math.h"
#include "flux/Scene/Camera.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Film.h"

namespace flux {
struct FLuxCLIOptions;

/// \brief A scene and the image to render from it.
struct LoadedScene {
    Ref<Context> context;
    Ref<Camera const> camera;
    FilmSpec film;

    /// The target number of samples per pixel.
    std::uint32_t samplesPerPixel;
};

/// \brief Loads the TOML scene that \p options names.
///
/// The command line controls wavefront permission even if the scene sets it.
/// \p mtlxRoot is the folder that holds the MaterialX \c libraries folder.
///
/// \par World medium
/// The optional table \c world_medium holds the properties of the \c Medium that fills the world.
/// It has no end, so a channel with absorption or scattering receives no light from the environment
/// map and from distant lights. Depth, IDs, and the denoising guides ignore it.
///
/// \par BSDF properties
/// - \c name: required string, which primitives use to refer to the BSDF.
///
/// \par Material properties
/// A material is a BSDF and an EDF. Only OptiX runs a material.
/// - \c name: required string, which primitives use to refer to the material.
/// - \c type: required, \c "materialx" makes the material the one that the shader of a MaterialX
///   material gives.
/// - \c file: required for \c "materialx", the path of a \c .mtlx document, resolved like the other
///   files of the scene.
/// - \c material: required for \c "materialx", the name of a \c surfacematerial of the document.
///
/// \par Primitive properties
/// - \c bsdf: the name of a BSDF.
/// - \c material: the name of a material, which gives the BSDF and the EDF of the primitive. A
///   primitive has either \c bsdf or \c material, and \c material excludes \c light.
/// - \c light: an area light, with its \c emission radiance.
///
/// \par Film properties
/// - \c resolution: required uint32 image resolution.
/// - \c num_samples: optional uint32 target sample count, defaults to 1.
[[nodiscard]] LoadedScene
loadTomlScene(FLuxCLIOptions const &options, std::filesystem::path const &mtlxRoot);
} // namespace flux

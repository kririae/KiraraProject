#include "flux/Embree/EmbreeKernel.h"

#include <cstdint>
#include <cstdlib>

#include "flux/Embree/EmbreeLaunchParams.h"
#include "flux/Integrator/GuideIntegrator.h"
#include "flux/Integrator/PathIntegratorImpl.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/CameraImpl.h"
#include "flux/Scene/FilmImpl.h"
#include "flux/Scene/LightSampling.h"
#include "flux/Shading/BSDFImpl.h"
#include "flux/Shading/Frame.h"

namespace flux::embree {
struct EmbreeEvaluator {
    /// Never runs: sync throws on a scene with a shader BSDF.
    [[noreturn]] static BSDFResult executeShaderBSDF(
        std::uint32_t, ShadingContext const &, Vec3f const &, Vec3f const &, bool, float,
        Vec2f const &
    ) noexcept {
        std::abort();
    }

    [[noreturn]] static BSDFGuideSample sampleShaderGuide(
        std::uint32_t, ShadingContext const &, Vec3f const &, float, Vec2f const &
    ) noexcept {
        std::abort();
    }

    /// Never runs: sync throws on a scene with a shader EDF.
    [[noreturn]] static Spectrum
    evaluateShaderEDF(std::uint32_t, Vec2f const &, Vec3f const &, Vec3f const &) noexcept {
        std::abort();
    }

    [[nodiscard]] static Vec4f evalImageTexture(
        std::uint32_t index, Vec2f uv, Vec2f const &duvdx, Vec2f const &duvdy
    ) noexcept {
        return getLaunchParams().scene.imageTexturePool.eval4f(index, uv, duvdx, duvdy);
    }
};

namespace {
constexpr auto bsdfDispatcher = BSDF::Dispatcher{.types = allBSDFTypes};
constexpr auto edfDispatcher = EDF::Dispatcher{.types = edfTypeBit(EDFType::Constant)};

void traceGuides(
    EmbreeLaunchParams const &params, CameraRay const &cameraRay, Sampler::Impl const &sampler,
    Spectrum &albedo, Vec3f &normal
) noexcept {
    auto const integrator = GuideIntegrator{
        .maxDepth = params.integrator.maxDepth,
        .filterGlossy = params.integrator.filterGlossy,
        .bsdfDispatcher = bsdfDispatcher,
        .edfDispatcher = edfDispatcher,
    };
    auto state = GuideState::fromCameraRay(cameraRay, sampler);
    while (state.depth < integrator.maxDepth) {
        EmbreeContext::Hit hit;
        if (!params.scene.intersect(state.ray, hit, state.visibility)) {
            integrator.onMiss<EmbreeEvaluator>(state, params.scene.lights.envMap);
            break;
        }
        auto const intr = params.scene.makeSurfaceInteraction(hit);
        if (!integrator.onSurfaceHit<EmbreeEvaluator>(state, params.scene.table, intr))
            break;
    }
    albedo = albedo + state.albedo;
    normal = normal + state.normal;
}
} // namespace

void renderPixel(EmbreeLaunchParams const &params, std::size_t pixelIndex) noexcept {
    auto const resolution = Vec2u{params.film.width, params.film.height};
    auto const pixel = Vec2u{
        static_cast<std::uint32_t>(pixelIndex % params.film.width),
        static_cast<std::uint32_t>(pixelIndex / params.film.width),
    };
    Vec3f colorSum{};
    Vec3f classASum{};
    Vec3f normalSum{};
    Vec3f albedoSum{};
    Vec2f depthSum{};

    // Without color, a path ends at its first event. The first hit supplies the depth and the IDs.
    auto integrator = params.integrator;
    if (!params.film.hasChannel<ColorChannel>())
        integrator.maxDepth = 0;

    auto const accumGuideSamples = params.film.getGuideSampleCount(params.accumSamples);
    auto const totalGuideSamples =
        params.film.getGuideSampleCount(params.accumSamples + params.samplesPerPixel);
    auto const guideSamples = totalGuideSamples - accumGuideSamples;

    for (std::uint32_t batchIndex = 0; batchIndex < params.samplesPerPixel; ++batchIndex) {
        auto sampler = params.sampler;
        sampler.startPixelSample(
            pixel, params.getSampleIndex(batchIndex), resolution, params.targetSamples
        );
        auto const cameraRay = params.camera.sampleRay(sampler, pixel, resolution);
        if (params.film.hasGuides() && batchIndex < guideSamples)
            traceGuides(params, cameraRay, sampler, albedoSum, normalSum);
        if (!params.film.hasPathOutputs())
            continue;

        auto path = PathState::fromCameraRay(cameraRay, sampler);
        auto ray = cameraRay.ray;
        while (path.active) {
            // (1) Intersection
            EmbreeContext::Hit hit;
            bool const hasHit{params.scene.intersect(ray, hit, path.visibility)};

            // (2) First hit
            if (hasHit && path.depth == 0) {
                float const depth{params.camera.getDepth(ray(hit.preliminary.distance))};
                depthSum = depthSum + Vec2f{depth, 1.0F};
                if (params.accumSamples == 0 && batchIndex == 0) {
                    auto const &primitive{params.scene.table.getPrimitive(hit.primitiveIndex)};
                    params.film.set<ObjectIdChannel>(pixel, primitive.objectId);
                    params.film.set<InstanceIdChannel>(pixel, primitive.instanceId);
                }
            }

            // (3) Free flight
            if (hasHit)
                ray.maxDistance = hit.preliminary.distance;
            float scatterDistance{};
            bool const hasScatter{
                integrator.sampleMediumScatter(path, params.scene.worldMedium, ray, scatterDistance)
            };

            // (4) Shading
            ShadowRay shadowRay{};
            if (hasScatter || hasHit) {
                // (4.1) Interaction
                MediumInteraction mediumIntr;
                SurfaceInteraction surfaceIntr;
                if (hasScatter)
                    mediumIntr = params.scene.worldMedium.makeInteraction(ray, scatterDistance);
                else
                    surfaceIntr = params.scene.makeSurfaceInteraction(hit);

                // (4.2) Light sampling
                Vec3f const u{path.sampler.get3D(SampleUse::Light, path.depth)};
                auto const light{sampleDirectLight<EmbreeEvaluator>(
                    params.scene, edfDispatcher,                                       //
                    hasScatter ? mediumIntr.getLightCtx() : surfaceIntr.getLightCtx(), //
                    u.x(), {u.y(), u.z()}
                )};

                // (4.3) Scattering
                if (hasScatter) {
                    shadowRay = integrator.onMediumScatter(path, mediumIntr, light);
                    ray = {.origin = mediumIntr.position, .direction = path.rayDirection};
                } else {
                    shadowRay = integrator.onSurfaceHit<EmbreeEvaluator>(
                        path, params.scene,            //
                        bsdfDispatcher, edfDispatcher, //
                        surfaceIntr, light
                    );
                    ray = surfaceIntr.spawnRay(path.rayDirection);
                }
                shadowRay.Ld = shadowRay.Ld * params.scene.worldMedium.transmittance(shadowRay.ray);

                // (4.4) Russian roulette
                if (path.active)
                    integrator.russianRoulette(path);
            } else {
                integrator.onMiss<EmbreeEvaluator>(path, params.scene);
            }

            // (5) Visibility
            if (shadowRay.Ld.norm2() != 0.0F && params.scene.isVisible(shadowRay.ray))
                path.radiance = path.radiance + shadowRay.Ld;
        }

        if (params.classAColor != nullptr &&
            isAdaptiveClassASample(params.accumSamples + batchIndex))
            classASum = classASum + path.radiance;
        else
            colorSum = colorSum + path.radiance;
    }

    auto const accumWeight = params.getAccumWeight();
    if (params.accumSamples != 0)
        params.film.scale(
            pixelIndex, accumWeight,
            static_cast<float>(accumGuideSamples) / static_cast<float>(totalGuideSamples)
        );
    auto const sampleWeight = params.getSampleWeight();
    if (params.classAColor != nullptr) {
        if (params.accumSamples != 0) {
            params.classAColor[pixelIndex] = params.classAColor[pixelIndex] * accumWeight;
            params.classBColor[pixelIndex] = params.classBColor[pixelIndex] * accumWeight;
        }
        params.classAColor[pixelIndex] = params.classAColor[pixelIndex] + classASum * sampleWeight;
        params.classBColor[pixelIndex] = params.classBColor[pixelIndex] + colorSum * sampleWeight;
        params.film.channels.get<ColorChannel>().data[pixelIndex] =
            params.classAColor[pixelIndex] + params.classBColor[pixelIndex];
    } else {
        params.film.accumulate<ColorChannel>(pixel, colorSum * sampleWeight);
    }
    auto const guideSampleWeight = 1.0F / static_cast<float>(totalGuideSamples);
    params.film.accumulate<NormalChannel>(pixel, normalSum * guideSampleWeight);
    params.film.accumulate<AlbedoChannel>(pixel, albedoSum * guideSampleWeight);
    params.film.accumulate<DepthChannel>(pixel, depthSum * sampleWeight);
}
} // namespace flux::embree

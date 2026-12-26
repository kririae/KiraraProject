#include "flux/Embree/EmbreeMegaKernel.h"

#include <cstdint>
#include <cstdlib>

#include "flux/Embree/EmbreeLaunchParams.h"
#include "flux/Integrator/CameraSampling.h"
#include "flux/Integrator/GuideIntegrator.h"
#include "flux/Integrator/PathIntegratorImpl.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/CameraImpl.h"
#include "flux/Scene/FilmImpl.h"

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
    Spectrum &albedoSum, Vec3f &normalSum
) noexcept {
    auto const integrator = GuideIntegrator{
        .maxDepth = params.integrator.maxDepth,
        .filterGlossy = params.integrator.filterGlossy,
        .bsdfDispatcher = bsdfDispatcher,
        .edfDispatcher = edfDispatcher,
    };

    auto state = GuideState{cameraRay, sampler};
    while (state.depth < integrator.maxDepth) {
        EmbreeContext::Hit hit;
        if (!params.scene.intersect(state.ray, hit)) {
            integrator.onMiss<EmbreeEvaluator>(state, params.scene.lightSampler.table.envMap);
            break;
        }

        auto const isect = params.scene.makeSurfaceInteraction(state.ray, hit);
        if (!integrator.onSurfaceHit<EmbreeEvaluator>(
                state, params.scene.table, isect, hit.preliminary.distance
            ))
            break;
    }

    albedoSum = albedoSum + state.albedo;
    normalSum = normalSum + state.normal;
}
} // namespace

void runMegaKernel(EmbreeLaunchParams const &params, std::size_t linearIndex) noexcept {
    auto const resolution = Vec2u{params.film.width, params.film.height};
    auto const pixel = Vec2u{
        static_cast<std::uint32_t>(linearIndex % params.film.width),
        static_cast<std::uint32_t>(linearIndex / params.film.width),
    };
    Vec3f colorSum{};
    Vec3f classASum{};
    Vec3f normalSum{};
    Vec3f albedoSum{};
    Vec2f depthSum{};
    auto const hasEnvMap = params.scene.lightSampler.table.envMap != nullptr;

    // Without color, a path only finds the depth and the IDs of its first hit.
    auto integrator = params.integrator;
    if (!params.film.hasChannel<ColorChannel>())
        integrator.maxDepth = 0;

    for (std::uint32_t batchIndex = 0; batchIndex < params.batchSize; ++batchIndex) {
        auto sampler = params.sampler;
        sampler.startPixelSample(
            pixel, params.getSampleIndex(batchIndex), resolution, params.targetSamples
        );
        auto const cameraRay = sampleCameraRay(params.camera, sampler, pixel, resolution);

        if (params.film.hasGuides())
            traceGuides(params, cameraRay, sampler, albedoSum, normalSum);
        if (!params.film.hasPathOutputs())
            continue;

        auto path = PathState::fromCameraRay(cameraRay, sampler);
        while (path.active) {
            auto const ray = path.getRay();
            EmbreeContext::Hit hit;
            if (!params.scene.intersect(ray, hit)) {
                integrator.onMiss<EmbreeEvaluator>(path, params.scene, hasEnvMap);
                break;
            }

            if (path.depth == 0) {
                auto const depth = params.camera.getDepth(ray(hit.preliminary.distance));
                depthSum = depthSum + Vec2f{depth, 1.0F};
                if (params.accumulatedSamples == 0 && batchIndex == 0) {
                    auto const &primitive = params.scene.table.getPrimitive(hit.primitiveIndex);
                    params.film.set<ObjectIdChannel>(pixel, primitive.objectId);
                    params.film.set<InstanceIdChannel>(pixel, primitive.instanceId);
                }
            }

            Ray shadowRay{};
            auto const Ld = integrator.onSurfaceHit<EmbreeEvaluator>(
                path, params.scene, hit, bsdfDispatcher, edfDispatcher, hasEnvMap, shadowRay
            );
            if (Ld.hmax() != 0.0F && params.scene.isVisible(shadowRay))
                path.radiance = path.radiance + Ld;
        }

        if (params.classAColor != nullptr &&
            isAdaptiveClassASample(params.accumulatedSamples + batchIndex))
            classASum = classASum + path.radiance;
        else
            colorSum = colorSum + path.radiance;
    }

    auto const accumulatedWeight = params.getAccumulatedWeight();
    if (params.accumulatedSamples != 0)
        params.film.scale(linearIndex, accumulatedWeight);
    auto const sampleWeight = params.getSampleWeight();
    if (params.classAColor != nullptr) {
        if (params.accumulatedSamples != 0) {
            params.classAColor[linearIndex] = params.classAColor[linearIndex] * accumulatedWeight;
            params.classBColor[linearIndex] = params.classBColor[linearIndex] * accumulatedWeight;
        }
        params.classAColor[linearIndex] =
            params.classAColor[linearIndex] + classASum * sampleWeight;
        params.classBColor[linearIndex] = params.classBColor[linearIndex] + colorSum * sampleWeight;
        params.film.channels.get<ColorChannel>().data[linearIndex] =
            params.classAColor[linearIndex] + params.classBColor[linearIndex];
    } else {
        params.film.accumulate<ColorChannel>(pixel, colorSum * sampleWeight);
    }
    params.film.accumulate<NormalChannel>(pixel, normalSum * sampleWeight);
    params.film.accumulate<AlbedoChannel>(pixel, albedoSum * sampleWeight);
    params.film.accumulate<DepthChannel>(pixel, depthSum * sampleWeight);
}
} // namespace flux::embree

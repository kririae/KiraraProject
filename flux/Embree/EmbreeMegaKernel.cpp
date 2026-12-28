#include "flux/Embree/EmbreeMegaKernel.h"

#include <cstdint>
#include <cstdlib>

#include "flux/Embree/EmbreeLaunchParams.h"
#include "flux/Integrator/CameraSampling.h"
#include "flux/Integrator/GuideIntegrator.h"
#include "flux/Integrator/PathIntegrator.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/CameraImpl.h"
#include "flux/Scene/FilmImpl.h"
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
    EmbreeLaunchParams const &params, CameraRaySample const &camera, Spectrum &albedo, Vec3f &normal
) noexcept {
    auto const integrator = GuideIntegrator{
        .maxDepth = params.integrator.maxDepth,
        .filterGlossy = params.integrator.filterGlossy,
        .bsdfDispatcher = bsdfDispatcher,
        .edfDispatcher = edfDispatcher,
    };
    auto state = GuideState{camera};
    while (state.depth < integrator.maxDepth) {
        EmbreeContext::Hit hit;
        if (!params.scene.intersect(state.ray, hit, state.visibility)) {
            integrator.onMiss<EmbreeEvaluator>(state, params.scene.lightSampler.table.envMap);
            break;
        }
        auto const isect = params.scene.makeSurfaceInteraction(state.ray, hit);
        if (!integrator.onSurfaceHit<EmbreeEvaluator>(
                state, params.scene.table, isect, hit.preliminary.distance
            ))
            break;
    }
    albedo = albedo + state.albedo;
    normal = normal + state.normal;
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
    auto const writesColor = params.film.hasChannel<ColorChannel>();

    auto const accumGuideSamples = params.film.getGuideSampleCount(params.accumSamples);
    auto const totalGuideSamples =
        params.film.getGuideSampleCount(params.accumSamples + params.samplesPerPixel);
    auto const guideBatchSize = totalGuideSamples - accumGuideSamples;

    for (std::uint32_t batchIndex = 0; batchIndex < params.samplesPerPixel; ++batchIndex) {
        auto const camera = sampleCameraRay(
            params.camera, params.sampler, pixel, params.getSampleIndex(batchIndex), resolution,
            params.targetSamples
        );
        if (params.film.hasGuides() && batchIndex < guideBatchSize)
            traceGuides(params, camera, albedoSum, normalSum);
        if (!params.film.hasPathOutputs())
            continue;

        auto state = PathState::fromCameraRay(camera);

        while (state.active) {
            EmbreeContext::Hit hit;
            auto const traced = state.getRay();
            if (!params.scene.intersect(traced, hit, state.visibility)) {
                if (writesColor)
                    params.integrator.onMiss<EmbreeEvaluator>(state, params.scene);
                else
                    params.integrator.onMiss(state);
                break;
            }

            auto const isect = params.scene.makeSurfaceInteraction(traced, hit);
            auto const &primitive = params.scene.table.getPrimitive(hit.primitiveIndex);
            auto const isPrimary = state.depth == 0;
            auto const wo = -traced.direction;
            if (writesColor)
                params.integrator.onEmitterHit<EmbreeEvaluator>(
                    state, params.scene, edfDispatcher, primitive, isect, wo
                );
            if (isPrimary) {
                depthSum = depthSum + Vec2f{params.camera.getDepth(isect.position), 1.0F};
                if (params.accumSamples == 0 && batchIndex == 0) {
                    params.film.set<ObjectIdChannel>(pixel, primitive.objectId);
                    params.film.set<InstanceIdChannel>(pixel, primitive.instanceId);
                }
            }
            if (!primitive.hasBSDF() || !writesColor || !params.integrator.canContinue(state))
                break;

            auto const directLight = params.integrator.sampleDirectLight<EmbreeEvaluator>(
                state, params.scene, edfDispatcher,
                {.position = isect.position, .normal = isect.geometricNormal},
                params.scene.lightSampler.table.envMap != nullptr
            );

            auto candidate = DirectLightCandidate{};
            {
                auto const frame = Frame{isect.shadingNormal};
                auto const localWo = frame.toLocal(wo);
                auto const localLightWi = frame.toLocal(directLight.wi);
                auto const u = state.sampler.get3D(SampleUse::Bsdf, state.depth);
                auto const uLobe = u.x();
                auto const uDirection = Vec2f{u.y(), u.z()};
                auto const &bsdf = params.scene.table.getBSDF(primitive.getBSDFIndex());
                auto footprint = state.footprint.unpack();
                footprint.propagate(hit.preliminary.distance);
                auto const ctx = makeShadingContext(
                    isect, traced.direction, footprint,
                    state.regularization.computeMinMicrofacetAlpha(params.integrator.filterGlossy)
                );
                auto const result = bsdfDispatcher.execute<EmbreeEvaluator>(
                    bsdf, ctx, localWo, localLightWi, directLight.pdf > 0.0F, uLobe, uDirection
                );

                candidate = params.integrator.makeDirectLightCandidate(
                    state.throughput, directLight, result.evaluation
                );
                params.integrator.onSurfaceHit(
                    state, isect, frame.toWorld(result.sample.wi), result.sample
                );
                if (state.active) {
                    result.sample.scatterFootprint(footprint);
                    state.footprint = PackedRayFootprint::pack(footprint);
                }
            }

            if (!candidate.valid)
                continue;

            auto const shadowRay = directLight.isInfLight()
                                       ? isect.spawnRay(directLight.wi)
                                       : isect.spawnRayTo(directLight.position, directLight.normal);
            if (params.scene.isVisible(shadowRay))
                state.radiance = state.radiance + candidate.contribution;
        }

        if (params.classAColor != nullptr &&
            isAdaptiveClassASample(params.accumSamples + batchIndex))
            classASum = classASum + state.radiance;
        else
            colorSum = colorSum + state.radiance;
    }

    auto const accumWeight = params.getAccumWeight();
    if (params.accumSamples != 0)
        params.film.scale(
            linearIndex, accumWeight,
            static_cast<float>(accumGuideSamples) / static_cast<float>(totalGuideSamples)
        );
    auto const sampleWeight = params.getSampleWeight();
    if (params.classAColor != nullptr) {
        if (params.accumSamples != 0) {
            params.classAColor[linearIndex] = params.classAColor[linearIndex] * accumWeight;
            params.classBColor[linearIndex] = params.classBColor[linearIndex] * accumWeight;
        }
        params.classAColor[linearIndex] =
            params.classAColor[linearIndex] + classASum * sampleWeight;
        params.classBColor[linearIndex] = params.classBColor[linearIndex] + colorSum * sampleWeight;
        params.film.channels.get<ColorChannel>().data[linearIndex] =
            params.classAColor[linearIndex] + params.classBColor[linearIndex];
    } else {
        params.film.accumulate<ColorChannel>(pixel, colorSum * sampleWeight);
    }
    auto const guideSampleWeight = 1.0F / static_cast<float>(totalGuideSamples);
    params.film.accumulate<NormalChannel>(pixel, normalSum * guideSampleWeight);
    params.film.accumulate<AlbedoChannel>(pixel, albedoSum * guideSampleWeight);
    params.film.accumulate<DepthChannel>(pixel, depthSum * sampleWeight);
}
} // namespace flux::embree

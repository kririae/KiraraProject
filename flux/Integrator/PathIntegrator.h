#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "flux/Core/Ray.h"
#include "flux/Core/RayFootprint.h"
#include "flux/Integrator/CameraSampling.h"
#include "flux/Integrator/PathRegularization.h"
#include "flux/Sampling/SamplerImpl.h"
#include "flux/Scene/Light.h"
#include "flux/Scene/LightSampler.h"
#include "flux/Scene/LightSamplingImpl.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/RenderObject.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"
#include "flux/Shading/Interaction.h"
#include "kira/Compiler.h"

namespace flux {
/// \brief Candidate contribution awaiting a visibility test.
struct DirectLightCandidate {
    Spectrum contribution{};
    bool valid{};
};

/// \brief State carried by one path between radiance traversals.
///
/// \verbatim
/// previous vertex -- rayDirection --> current hit
///                    \---- previous light context and BSDF PDF
/// \endverbatim
///
/// A BSDF sample replaces \c rayDirection and records the data needed when the
/// ray it starts reaches an emitter.
struct PathState {
    /// Sampling sequence advanced across path vertices.
    Sampler::Impl sampler;
    /// Direction the last vertex scattered into, which the next radiance traversal follows.
    Vec3f rayDirection;
    /// Radiance accumulated by this sample.
    Spectrum radiance{};
    /// Path throughput carried by the next ray.
    Spectrum throughput{1.0F, 1.0F, 1.0F};
    /// Product of relative IORs along the path.
    float eta{1.0F};

public:
    /// Previous vertex used to evaluate the light-sampling PDF at an emitter.
    LightSamplingContext prevLightCtx{};
    /// BSDF PDF that produced \c rayDirection.
    float prevBSDFPdf{};
    PathRegularization regularization{};
    PackedRayFootprint footprint{};
    /// Number of surface interactions that produced a continuation ray.
    std::uint32_t depth{};
    /// Whether another radiance vertex should be processed.
    bool active{true};
    /// Whether the BSDF sample that produced \c rayDirection was discrete.
    bool prevDelta{};
    RayVisibility visibility{RayVisibility::Camera};

public:
    [[nodiscard]] KIRA_HOST_DEVICE static PathState
    fromCameraRay(CameraRaySample const &sample) noexcept {
        return {
            .sampler = sample.sampler,
            .rayDirection = sample.ray.direction,
            .prevLightCtx = {.position = sample.ray.origin},
            .footprint = sample.footprint,
        };
    }

    /// \brief Returns the ray for the next radiance traversal.
    ///
    /// The ray starts at \c prevLightCtx.position, offset along \c prevLightCtx.normal as
    /// \c SurfaceInteraction::spawnRay offsets it. A zero normal, as at the camera, leaves the
    /// origin unoffset.
    [[nodiscard]] KIRA_HOST_DEVICE Ray getRay() const noexcept {
        return {
            .origin = offsetRayOrigin(prevLightCtx.position, prevLightCtx.normal, rayDirection),
            .direction = rayDirection,
        };
    }
};

/// \brief Estimates radiance with path tracing.
class PathIntegrator final : public RenderObject {
    friend class TXContext;

public:
    /// \brief Advances one path between traversal calls.
    ///
    /// Renderer backends own traversal and scheduling. This type handles the
    /// transport steps shared by those backends.
    struct Impl {
        /// Maximum number of path vertices.
        ///
        /// A value of zero adds no radiance. A value of one only evaluates directly visible
        /// emission.
        std::uint32_t maxDepth;
        /// RR applies at and after this path depth.
        std::uint32_t rrDepth;
        /// Glossy path regularization strength. Zero disables regularization.
        float filterGlossy;

    public:
        Impl() = default;

        KIRA_HOST_DEVICE
        Impl(std::uint32_t maxDepth, std::uint32_t rrDepth, float filterGlossy = 0.0F) noexcept
            : maxDepth(maxDepth), rrDepth(rrDepth), filterGlossy(filterGlossy) {}

        /// \brief Returns the power-heuristic weight for the first PDF.
        [[nodiscard]] KIRA_HOST_DEVICE static float
        misWeight(float firstPdf, float secondPdf) noexcept {
            firstPdf *= firstPdf;
            secondPdf *= secondPdf;
            return firstPdf / (firstPdf + secondPdf);
        }

        /// \brief Terminates a path that escaped the scene.
        KIRA_HOST_DEVICE void onMiss(PathState &state) const noexcept { state.active = false; }

        /// \brief Adds environment emission and terminates an escaped path.
        template <typename Evaluator, typename BackendContext>
        KIRA_HOST_DEVICE void
        onMiss(PathState &state, BackendContext const &backend) const noexcept {
            auto const *envMap = backend.lightSampler.table.envMap;
            if (!envMap || state.depth >= maxDepth) {
                state.active = false;
                return;
            }

            auto radiance = Spectrum{};
            auto weight = 1.0F;
            auto const coneAngle = state.footprint.unpack().angle();
            if (state.depth > 0 && !state.prevDelta) {
                float envMapPdf;
                radiance = envMap->template evalAndPdf<Evaluator>(
                    state.rayDirection, coneAngle, envMapPdf
                );
                auto const selectPmf = backend.lightSampler.pmf(
                    state.prevLightCtx, {.type = LightType::EnvMap, .index = 0}
                );
                weight = misWeight(state.prevBSDFPdf, selectPmf * envMapPdf);
            } else
                radiance = envMap->template eval<Evaluator>(state.rayDirection, coneAngle);

            state.radiance = state.radiance + state.throughput * radiance * weight;
            state.active = false;
        }

        [[nodiscard]] KIRA_HOST_DEVICE bool canContinue(PathState const &state) const noexcept {
            return state.depth + 1 < maxDepth;
        }

        /// \brief Terminates a surface path that has no scattering model.
        KIRA_HOST_DEVICE void onSurfaceHit(PathState &state) const noexcept {
            state.active = false;
        }

        /// \brief Samples one light for next-event estimation.
        ///
        /// Light selection and the position on the light come from one 3D sample. The
        /// returned PDF includes light selection.
        template <typename Evaluator, typename BackendContext>
        [[nodiscard]] KIRA_HOST_DEVICE DirectLightSample sampleDirectLight(
            PathState &state, BackendContext const &backend, EDF::Dispatcher const &edfDispatcher,
            LightSamplingContext const &ctx, bool hasEnvMap
        ) const noexcept {
            auto const u = state.sampler.get3D(SampleUse::Light, state.depth);
            auto const uSelect = u.x();
            auto const uLight = Vec2f{u.y(), u.z()};
            return flux::sampleDirectLight<Evaluator>(
                backend, edfDispatcher, ctx, uSelect, uLight, hasEnvMap
            );
        }

        [[nodiscard]] KIRA_HOST_DEVICE KIRA_FORCEINLINE DirectLightCandidate
        makeDirectLightCandidate(
            Spectrum const &throughput, DirectLightSample const &lightSample,
            BSDFEvaluation const &evaluation
        ) const noexcept {
            if (lightSample.pdf <= 0.0F || lightSample.radiance.norm2() == 0.0F ||
                evaluation.value.norm2() == 0.0F)
                return {};

            auto mis = 1.0F;
            if (!lightSample.delta)
                mis = misWeight(lightSample.pdf, evaluation.pdf);
            return {
                .contribution = throughput * evaluation.value * lightSample.radiance *
                                (mis * lightSample.weight / lightSample.pdf),
                .valid = true,
            };
        }

        /// \brief Adds emission at the current surface with the BSDF-sampling MIS weight.
        ///
        /// A shader EDF evaluates with zero texture derivatives.
        template <typename Evaluator, typename BackendContext>
        KIRA_HOST_DEVICE void onEmitterHit(
            PathState &state, BackendContext const &backend, EDF::Dispatcher const &edfDispatcher,
            Primitive::Impl const &prim, SurfaceInteraction const &isect, Vec3f const &wo
        ) const noexcept {
            if (!prim.hasEDF() || state.depth >= maxDepth)
                return;

            auto weight = 1.0F;
            if (state.depth > 0 && !state.prevDelta) {
                auto const lightPdf = backend.pdfDirectLight(state.prevLightCtx, isect);
                weight = misWeight(state.prevBSDFPdf, lightPdf);
            }

            auto const emission = edfDispatcher.evaluate<Evaluator>(
                backend.table.getEDF(prim.getEDFIndex()), isect, wo
            );
            state.radiance = state.radiance + state.throughput * emission * weight;
        }

        /// \brief Applies a BSDF sample at the current surface.
        ///
        /// Replaces what \p state carries from the previous vertex, even if the path ends here.
        ///
        /// \param wi World-space direction toward the next path vertex.
        KIRA_HOST_DEVICE void onSurfaceHit(
            PathState &state, SurfaceInteraction const &isect, Vec3f const &wi,
            BSDFSample const &sample
        ) const noexcept {
            state.prevLightCtx = {
                .position = isect.position,
                .normal = isect.geometricNormal,
            };
            state.prevBSDFPdf = sample.pdf;
            state.prevDelta = sample.isDelta();
            if (!state.prevDelta)
                state.visibility = RayVisibility::Secondary;
            state.regularization.update(sample);
            state.rayDirection = wi;
            state.throughput = state.throughput * sample.weight;
            state.eta *= sample.eta;
            ++state.depth;

            if (sample.pdf <= 0.0F || state.throughput.hmax() == 0.0F) {
                state.active = false;
                return;
            }

            auto const continueProb = state.throughput.hmax() * state.eta * state.eta;
            if (state.depth < rrDepth || continueProb >= 1.0F)
                return;
            if (state.sampler.get1D(SampleUse::Terminate, state.depth) >= continueProb) {
                state.active = false;
                return;
            }
            state.throughput = state.throughput / continueProb;
        }
    };

    [[nodiscard]] Impl getImpl() const noexcept { return impl_; }

    [[nodiscard]] bool isRoot() const noexcept override { return true; }

    /// \brief Returns whether OptiX radiance traversal requests shader execution reordering.
    [[nodiscard]] bool usesShaderReorder() const noexcept { return shaderReorder_; }

    /// \brief Returns whether an OptiX path may suspend at an unshaded hit and resume later.
    [[nodiscard]] bool usesWavefront() const noexcept { return wavefront_; }

    [[nodiscard]] std::uint32_t getChunkSize() const noexcept { return chunkSize_; }

    [[nodiscard]] LightSamplerType getLightSamplerType() const noexcept {
        return lightSamplerType_;
    }

private:
    PathIntegrator(TXContext &tx, kira::Properties const &props);

    Impl impl_;
    bool shaderReorder_;
    bool wavefront_;
    std::uint32_t chunkSize_;
    LightSamplerType lightSamplerType_;
};

static_assert(std::is_standard_layout_v<DirectLightCandidate>);
static_assert(std::is_trivially_copyable_v<DirectLightCandidate>);
static_assert(std::is_standard_layout_v<PathState>);
static_assert(std::is_trivially_copyable_v<PathState>);
static_assert(sizeof(PathState) <= 112, "PathState carry-over grew");
static_assert(std::is_standard_layout_v<PathIntegrator::Impl>);
static_assert(std::is_trivially_copyable_v<PathIntegrator::Impl>);
} // namespace flux

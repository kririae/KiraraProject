#include "flux/Hydra/Renderer.h"

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/work/loops.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include "flux/Hydra/Camera.h"
#include "flux/Hydra/RenderBuffer.h"
#include "flux/Hydra/RenderParam.h"
#include "flux/Hydra/RenderSettings.h"
#include "flux/Scene/Context.h"

namespace {
/// \brief The terms of a projection that map the depth channel of a pixel to its clip depth.
struct ClipDepthTerms {
    float numeratorX;
    float numeratorY;
    float denominatorX;
    float denominatorY;
};

/// \brief Writes the clip depths of \p depths to \p clipDepths, with the terms of a projection.
///
/// A pixel has world depth x / y and clip depth (P22 z + P32) / (P23 z + P33) mapped from [-1, 1]
/// to [0, 1], with z = -s * x / y for the view-z scale s in \p terms. Scaling both terms by y
/// leaves one division. A pixel without a hit has x = y = 0, and its miss flag added to both terms
/// gives 0.5 / 1 + 0.5 = 1.
void toClipDepths(
    ClipDepthTerms terms, std::span<flux::Vec2f const> depths, float *__restrict clipDepths
) {
    for (std::size_t index = 0; index < depths.size(); ++index) {
        auto const &depth = depths[index];
        auto const missed = static_cast<float>(depth.y() == 0.0F);
        auto const numerator =
            terms.numeratorX * depth.x() + terms.numeratorY * depth.y() + 0.5F * missed;
        auto const denominator =
            terms.denominatorX * depth.x() + terms.denominatorY * depth.y() + missed;
        clipDepths[index] = numerator / denominator + 0.5F;
    }
}

/// \brief Converts \p depths to the depths of Hydra's depth AOV, which \p worldToView and
/// \p projection map to [0, 1].
///
/// A pixel that no sample hit is at the far plane, 1.
[[nodiscard]] std::vector<float> toClipDepths(
    std::span<flux::Vec2f const> depths, pxr::GfMatrix4d const &worldToView,
    pxr::GfMatrix4d const &projection
) {
    auto const viewZScale =
        pxr::GfVec3d{worldToView[0][2], worldToView[1][2], worldToView[2][2]}.GetLength();
    auto const terms = ClipDepthTerms{
        .numeratorX = static_cast<float>(-0.5 * projection[2][2] * viewZScale),
        .numeratorY = static_cast<float>(0.5 * projection[3][2]),
        .denominatorX = static_cast<float>(-projection[2][3] * viewZScale),
        .denominatorY = static_cast<float>(projection[3][3]),
    };

    std::vector<float> clipDepths(depths.size());
    pxr::WorkParallelForN(depths.size(), [&](std::size_t begin, std::size_t end) {
        toClipDepths(terms, depths.subspan(begin, end - begin), clipDepths.data() + begin);
    });
    return clipDepths;
}

void writeChannel(
    HdFLuxRenderBuffer &buffer, flux::Film const &film, flux::FilmChannels channel,
    HdFLuxRenderSpec::View const &view
) {
    switch (channel) {
    case flux::FilmChannels::Color: buffer.Write(film.getChannel<flux::ColorChannel>()); return;
    case flux::FilmChannels::Normal: buffer.Write(film.getChannel<flux::NormalChannel>()); return;
    case flux::FilmChannels::Albedo: buffer.Write(film.getChannel<flux::AlbedoChannel>()); return;
    case flux::FilmChannels::Depth:
        buffer.Write(
            toClipDepths(film.getChannel<flux::DepthChannel>(), view.worldToView, view.projection)
        );
        return;
    case flux::FilmChannels::ObjectId:
        buffer.Write(film.getChannel<flux::ObjectIdChannel>());
        return;
    case flux::FilmChannels::InstanceId:
        buffer.Write(film.getChannel<flux::InstanceIdChannel>());
        return;
    case flux::FilmChannels::DenoisedColor:
        buffer.Write(film.getChannel<flux::DenoisedColorChannel>());
        return;
    default: return;
    }
}

[[nodiscard]] std::optional<flux::FilmSpec> toFilmSpec(HdFLuxRenderSpec const &spec) {
    if (spec.channels == flux::FilmChannels::None || !spec.view)
        return std::nullopt;
    return flux::FilmSpec{.resolution = spec.resolution, .channels = spec.channels};
}
} // namespace

HdFLuxRenderer::Accumulation::Accumulation(
    flux::OptixDeviceSession const &session, flux::FilmSpec const &spec,
    HdFLuxRenderSpec::View const &view, std::uint64_t targetSamples,
    flux::AdaptiveSamplingSpec adaptiveSampling
)
    : accumulationBuffer{session, spec, targetSamples, adaptiveSampling}, film{spec},
      camera{flux::Camera::create()}, start{std::chrono::steady_clock::now()} {
    HdFLuxSetCamera(
        *camera, view.worldToView, view.projection,
        static_cast<double>(spec.resolution.x()) / spec.resolution.y()
    );
}

HdFLuxRenderer::HdFLuxRenderer(HdFLuxRenderParam &param, pxr::HdRenderThread &renderThread)
    : param_{param}, renderThread_{renderThread},
      syncedVersion_{param.GetHandler().getSyncedVersion()},
      schedule_{HdFLuxDefaultConvergedSamplesPerPixel, HdFLuxDefaultInteractiveSamplesPerLaunch} {}

void HdFLuxRenderer::StartRender(
    HdFLuxRenderSpec spec, std::span<Output const> outputs, HdFLuxSampleSchedule const &schedule
) {
    if (param_.HasFailed())
        return;

    if (schedule.Denoises() && flux::any(spec.channels & flux::FilmChannels::Color))
        spec.channels = spec.channels | flux::FilmChannels::Albedo | flux::FilmChannels::Normal |
                        flux::FilmChannels::DenoisedColor;

    auto const syncedVersion = param_.GetHandler().getSyncedVersion();
    auto const imageChanged = syncedVersion != syncedVersion_ || spec != spec_;
    if (imageChanged || schedule != schedule_ || !std::ranges::equal(outputs, outputs_)) {
        renderThread_.StopRender();

        auto const refreshEmptyTarget =
            !imageChanged && accumulation_ &&
            accumulation_->accumulationBuffer.getSampleCount() == 0 &&
            schedule.GetTarget() != accumulation_->accumulationBuffer.getTargetSampleCount();
        bool const adaptiveSamplingChanged{
            !imageChanged && accumulation_ &&
            schedule.GetAdaptiveSamplingSpec() !=
                accumulation_->accumulationBuffer.getAdaptiveSamplingSpec()
        };
        if (imageChanged || refreshEmptyTarget || adaptiveSamplingChanged) {
            syncedVersion_ = syncedVersion;
            spec_ = spec;
            auto const film = toFilmSpec(spec);
            accumulation_ = film ? std::make_unique<Accumulation>(
                                       param_.GetDeviceSession(), *film, *spec.view,
                                       schedule.GetTarget(), schedule.GetAdaptiveSamplingSpec()
                                   )
                                 : nullptr;
        }

        schedule_ = schedule;
        outputs_.assign(outputs.begin(), outputs.end());
        updateDenoiser();
        setConverged(false);
    }

    if (!IsConverged())
        renderThread_.StartRender();
}

bool HdFLuxRenderer::IsConverged() const {
    return param_.HasFailed() || std::ranges::all_of(outputs_, [](Output const &output) {
        return output.buffer->IsConverged();
    });
}

void HdFLuxRenderer::Render() noexcept try {
    while (true) {
        while (renderThread_.IsPauseRequested() && !renderThread_.IsStopRequested())
            std::this_thread::sleep_for(std::chrono::milliseconds{10});
        if (renderThread_.IsStopRequested() || param_.HasFailed())
            return;

        if (!isComplete())
            launch();
        if (auto const publication = getPublication();
            publication != HdFLuxSampleSchedule::Publication::None)
            publish(publication);
        publishProgress();

        if (isComplete()) {
            setConverged(true);
            return;
        }
    }
} catch (...) { param_.ReportFailure(); }

bool HdFLuxRenderer::isComplete() const {
    if (!accumulation_)
        return true;
    auto const &buffer = accumulation_->accumulationBuffer;
    return schedule_.IsComplete(buffer.getSampleCount(), buffer.getActivePixelCount());
}

void HdFLuxRenderer::updateDenoiser() {
    if (!accumulation_ || !flux::any(spec_.channels & flux::FilmChannels::DenoisedColor)) {
        denoiser_.reset();
        return;
    }

    if (!denoiser_ || !(denoiser_->getResolution() == spec_.resolution))
        denoiser_ =
            std::make_unique<flux::OptixFilmDenoiser>(param_.GetDeviceSession(), spec_.resolution);
}

void HdFLuxRenderer::launch() {
    auto &accumulation = *accumulation_;
    auto const pixelCount = std::uint64_t{spec_.resolution.x()} * spec_.resolution.y();
    auto const count =
        schedule_.GetNextSampleCount(accumulation.accumulationBuffer.getSampleCount(), pixelCount);

    accumulation.stats +=
        param_.GetHandler().render(*accumulation.camera, accumulation.accumulationBuffer, count);
    if (accumulation.launchesSinceDenoise)
        ++*accumulation.launchesSinceDenoise;

    if (isComplete())
        accumulation.stats.log();
}

HdFLuxSampleSchedule::Publication HdFLuxRenderer::getPublication() const {
    if (!denoiser_)
        return HdFLuxSampleSchedule::Publication::Noisy;
    auto const &buffer = accumulation_->accumulationBuffer;
    return schedule_.GetPublication(
        buffer.getSampleCount(), accumulation_->launchesSinceDenoise, buffer.getActivePixelCount()
    );
}

void HdFLuxRenderer::publish(HdFLuxSampleSchedule::Publication publication) {
    if (accumulation_) {
        auto &accumulation = *accumulation_;
        if (publication == HdFLuxSampleSchedule::Publication::Denoised) {
            denoiser_->denoise(accumulation.accumulationBuffer.getImpl());
            accumulation.launchesSinceDenoise = 0;
        }
        accumulation.accumulationBuffer.download(accumulation.film);
    }
    writeOutputs(publication);
}

void HdFLuxRenderer::writeOutputs(HdFLuxSampleSchedule::Publication publication) const {
    auto const hasSamples = accumulation_ && accumulation_->accumulationBuffer.getSampleCount() > 0;
    auto const color = publication == HdFLuxSampleSchedule::Publication::Denoised
                           ? flux::FilmChannels::DenoisedColor
                           : flux::FilmChannels::Color;

    for (auto const &output : outputs_) {
        if (!hasSamples || output.channel == flux::FilmChannels::None) {
            if (!output.clearValue.IsEmpty())
                output.buffer->Clear(output.clearValue);
            continue;
        }

        auto const channel = output.channel == flux::FilmChannels::Color ? color : output.channel;
        writeChannel(*output.buffer, accumulation_->film, channel, *spec_.view);
    }
}

void HdFLuxRenderer::publishProgress() {
    if (!accumulation_) {
        percentDone_ = 0.0;
        totalClockTime_ = 0.0;
        return;
    }

    if (isComplete()) {
        percentDone_ = 100.0;
    } else {
        auto const target = schedule_.GetTarget();
        auto const samples = accumulation_->accumulationBuffer.getSampleCount();
        percentDone_ = 100.0 * static_cast<double>(samples) / static_cast<double>(target);
    }
    totalClockTime_ =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - accumulation_->start)
            .count();
}

void HdFLuxRenderer::setConverged(bool converged) const {
    for (auto const &output : outputs_)
        output.buffer->SetConverged(converged);
}

#include "flux/Hydra/RenderDelegate.h"

#include <pxr/base/tf/diagnostic.h>
#include <pxr/imaging/hd/bprim.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/instancer.h>
#include <pxr/imaging/hd/resourceRegistry.h>
#include <pxr/imaging/hd/rprim.h>
#include <pxr/imaging/hd/sprim.h>
#include <pxr/imaging/hd/tokens.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>

#include "flux/Hydra/AovMapping.h"
#include "flux/Hydra/AreaLight.h"
#include "flux/Hydra/DistantLight.h"
#include "flux/Hydra/DomeLight.h"
#include "flux/Hydra/Instancer.h"
#include "flux/Hydra/Material.h"
#include "flux/Hydra/Mesh.h"
#include "flux/Hydra/RenderBuffer.h"
#include "flux/Hydra/RenderParam.h"
#include "flux/Hydra/RenderPass.h"
#include "flux/Hydra/RenderSettings.h"
#include "flux/Hydra/Renderer.h"
#include "flux/Optix/OptixHandler.h"
#include "flux/Scene/AdaptiveSampling.h"
#include "flux/Scene/Context.h"
#include "kira/Compiler.h"
#include "kira/Properties.h"

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PUBLIC_TOKENS(HdFLuxRenderSettingsTokens, HDFLUX_RENDER_SETTINGS_TOKENS);

PXR_NAMESPACE_CLOSE_SCOPE

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    Tokens,
    (mtlx)
    (independent)
    (megakernel)
    (power)
    (q02m3)
    (ser)
    (sobol)
    (tree)
    (wavefront)
    (z02m3)
);
// clang-format on

pxr::TfToken toToken(flux::SamplerType type) {
    switch (type) {
    case flux::SamplerType::Independent: return Tokens->independent;
    case flux::SamplerType::Sobol: return Tokens->sobol;
    case flux::SamplerType::Q02M3: return Tokens->q02m3;
    case flux::SamplerType::Z02M3: return Tokens->z02m3;
    }
    KIRA_UNREACHABLE();
}

pxr::TfToken toToken(flux::LightSamplerType type) {
    switch (type) {
    case flux::LightSamplerType::Power: return Tokens->power;
    case flux::LightSamplerType::Tree: return Tokens->tree;
    }
    KIRA_UNREACHABLE();
}

std::uint32_t getUnsignedSetting(
    pxr::HdRenderDelegate const &delegate, pxr::TfToken const &key, std::uint32_t defaultValue,
    std::uint32_t minimum = 0
) {
    auto const value = delegate.GetRenderSetting<int>(key, static_cast<int>(defaultValue));
    if (value < static_cast<int>(minimum)) {
        TF_WARN("%s is %d, using %u", key.GetText(), value, minimum);
        return minimum;
    }
    return static_cast<std::uint32_t>(value);
}

float getNonNegativeFloatSetting(
    pxr::HdRenderDelegate const &delegate, pxr::TfToken const &key, float defaultValue
) {
    auto const value =
        pxr::VtValue::Cast<float>(delegate.GetRenderSetting(key)).GetWithDefault(defaultValue);
    if (value < 0.0F) {
        TF_WARN("%s is %g, using 0", key.GetText(), static_cast<double>(value));
        return 0.0F;
    }
    return value;
}

flux::AdaptiveSamplingSpec makeAdaptiveSamplingSpec(pxr::HdRenderDelegate const &delegate) {
    flux::AdaptiveSamplingSpec spec{};
    spec.noiseThreshold = getNonNegativeFloatSetting(
        delegate, HdFLuxRenderSettingsTokens->noiseThreshold, spec.noiseThreshold
    );

    auto const minSamples = delegate.GetRenderSetting<int>(
        HdFLuxRenderSettingsTokens->minSamples, static_cast<int>(spec.minSamples)
    );
    if (minSamples < static_cast<int>(flux::AdaptiveSamplingSpec::minSupportedSamples)) {
        TF_WARN(
            "%s is %d, using %u", HdFLuxRenderSettingsTokens->minSamples.GetText(), minSamples,
            flux::AdaptiveSamplingSpec::minSupportedSamples
        );
        spec.minSamples = flux::AdaptiveSamplingSpec::minSupportedSamples;
    } else {
        spec.minSamples = static_cast<std::uint32_t>(minSamples);
    }

    return spec;
}

HdFLuxSampleSchedule makeSchedule(pxr::HdRenderDelegate const &delegate) {
    static pxr::TfToken const huskRenderMode{"renderMode"};
    auto const batch =
        !delegate.GetRenderSetting<bool>(pxr::HdRenderSettingsTokens->enableInteractive, true) ||
        delegate.GetRenderSetting<std::string>(huskRenderMode, {}) == "batch";
    auto const target = delegate.GetRenderSetting<int>(
        pxr::HdRenderSettingsTokens->convergedSamplesPerPixel, HdFLuxDefaultConvergedSamplesPerPixel
    );

    std::optional<HdFLuxSampleSchedule::DenoiseCadence> denoiseCadence;
    if (delegate.GetRenderSetting<bool>(HdFLuxRenderSettingsTokens->denoise, HdFLuxDefaultDenoise))
        denoiseCadence = HdFLuxSampleSchedule::DenoiseCadence{
            .startSample = batch ? target
                                 : delegate.GetRenderSetting<int>(
                                       HdFLuxRenderSettingsTokens->denoiseStartSample,
                                       HdFLuxDefaultDenoiseStartSample
                                   ),
            .launchesPerDenoise = delegate.GetRenderSetting<int>(
                HdFLuxRenderSettingsTokens->launchesPerDenoise, HdFLuxDefaultLaunchesPerDenoise
            ),
        };

    return {
        target,
        delegate.GetRenderSetting<int>(
            HdFLuxRenderSettingsTokens->interactiveSamplesPerLaunch,
            HdFLuxDefaultInteractiveSamplesPerLaunch
        ),
        batch ? HdFLuxSampleSchedule::Mode::Batch : HdFLuxSampleSchedule::Mode::Interactive,
        denoiseCadence,
        makeAdaptiveSamplingSpec(delegate),
    };
}

pxr::TfToken getChoiceSetting(
    pxr::HdRenderDelegate const &delegate, pxr::TfToken const &key,
    std::initializer_list<pxr::TfToken> choices, pxr::TfToken const &defaultValue
) {
    auto const value = delegate.GetRenderSetting(key);
    auto const name =
        value.IsHolding<pxr::TfToken>()
            ? value.UncheckedGet<pxr::TfToken>()
            : pxr::TfToken{value.GetWithDefault<std::string>(defaultValue.GetString())};
    if (std::ranges::find(choices, name) != choices.end())
        return name;

    TF_WARN("%s is '%s', using '%s'", key.GetText(), name.GetText(), defaultValue.GetText());
    return defaultValue;
}
} // namespace

HdFLuxRenderDelegate::HdFLuxRenderDelegate(
    std::filesystem::path const &mtlxRoot, pxr::HdRenderSettingsMap const &settingsMap
)
    : pxr::HdRenderDelegate(settingsMap),
      resourceRegistry_(std::make_shared<pxr::HdResourceRegistry>()),
      renderParam_(std::make_unique<HdFLuxRenderParam>(mtlxRoot, renderThread_)),
      renderer_(std::make_unique<HdFLuxRenderer>(*renderParam_, renderThread_)),
      schedule_(HdFLuxDefaultConvergedSamplesPerPixel, HdFLuxDefaultInteractiveSamplesPerLaunch),
      defaultIntegrator_(renderParam_->GetContext()->getActiveIntegrator()->getImpl()),
      defaultLightSampler_(
          renderParam_->GetContext()->getActiveIntegrator()->getLightSamplerType()
      ),
      defaultSampler_(renderParam_->GetContext()->getActiveSampler()->getType()),
      defaultSampleOffset_(renderParam_->GetContext()->getActiveSampler()->getSampleOffset()) {
    _PopulateDefaultSettings(GetRenderSettingDescriptors());

    renderThread_.SetRenderCallback([renderer = renderer_.get()] { renderer->Render(); });
    renderThread_.StartThread();
}

HdFLuxRenderDelegate::~HdFLuxRenderDelegate() { renderThread_.StopThread(); }

pxr::TfTokenVector const &HdFLuxRenderDelegate::GetSupportedRprimTypes() const {
    static auto const Types = pxr::TfTokenVector{pxr::HdPrimTypeTokens->mesh};
    return Types;
}

pxr::TfTokenVector const &HdFLuxRenderDelegate::GetSupportedSprimTypes() const {
    static auto const Types = pxr::TfTokenVector{
        pxr::HdPrimTypeTokens->camera,      pxr::HdPrimTypeTokens->domeLight,
        pxr::HdPrimTypeTokens->rectLight,   pxr::HdPrimTypeTokens->diskLight,
        pxr::HdPrimTypeTokens->sphereLight, pxr::HdPrimTypeTokens->cylinderLight,
        pxr::HdPrimTypeTokens->material,    pxr::HdPrimTypeTokens->distantLight,
    };
    return Types;
}

pxr::TfTokenVector const &HdFLuxRenderDelegate::GetSupportedBprimTypes() const {
    static auto const Types = pxr::TfTokenVector{pxr::HdPrimTypeTokens->renderBuffer};
    return Types;
}

pxr::TfToken HdFLuxRenderDelegate::GetMaterialBindingPurpose() const { return pxr::HdTokens->full; }

pxr::TfTokenVector HdFLuxRenderDelegate::GetMaterialRenderContexts() const {
    return {Tokens->mtlx};
}

pxr::HdResourceRegistrySharedPtr HdFLuxRenderDelegate::GetResourceRegistry() const {
    return resourceRegistry_;
}

pxr::HdRenderParam *HdFLuxRenderDelegate::GetRenderParam() const { return renderParam_.get(); }

pxr::HdRenderPassSharedPtr HdFLuxRenderDelegate::CreateRenderPass(
    pxr::HdRenderIndex *index, pxr::HdRprimCollection const &collection
) {
    return std::make_shared<HdFLuxRenderPass>(
        index, collection, *renderParam_, *renderer_, schedule_
    );
}

pxr::HdInstancer *
HdFLuxRenderDelegate::CreateInstancer(pxr::HdSceneDelegate *delegate, pxr::SdfPath const &id) {
    return new HdFLuxInstancer(delegate, id);
}

void HdFLuxRenderDelegate::DestroyInstancer(pxr::HdInstancer *instancer) { delete instancer; }

pxr::HdRprim *
HdFLuxRenderDelegate::CreateRprim(pxr::TfToken const &typeId, pxr::SdfPath const &rprimId) {
    if (typeId == pxr::HdPrimTypeTokens->mesh)
        return new HdFLuxMesh(rprimId);
    return nullptr;
}

void HdFLuxRenderDelegate::DestroyRprim(pxr::HdRprim *rprim) { delete rprim; }

pxr::HdSprim *
HdFLuxRenderDelegate::CreateSprim(pxr::TfToken const &typeId, pxr::SdfPath const &sprimId) {
    if (typeId == pxr::HdPrimTypeTokens->camera)
        return new pxr::HdCamera(sprimId);
    if (typeId == pxr::HdPrimTypeTokens->domeLight)
        return new HdFLuxDomeLight(sprimId);
    if (typeId == pxr::HdPrimTypeTokens->distantLight)
        return new HdFLuxDistantLight(sprimId);
    if (typeId == pxr::HdPrimTypeTokens->rectLight || typeId == pxr::HdPrimTypeTokens->diskLight ||
        typeId == pxr::HdPrimTypeTokens->sphereLight ||
        typeId == pxr::HdPrimTypeTokens->cylinderLight)
        return new HdFLuxAreaLight(sprimId, typeId);
    if (typeId == pxr::HdPrimTypeTokens->material)
        return new HdFLuxMaterial(sprimId);
    return nullptr;
}

pxr::HdSprim *HdFLuxRenderDelegate::CreateFallbackSprim(pxr::TfToken const &typeId) {
    return CreateSprim(typeId, pxr::SdfPath::EmptyPath());
}

void HdFLuxRenderDelegate::DestroySprim(pxr::HdSprim *sprim) { delete sprim; }

pxr::HdBprim *
HdFLuxRenderDelegate::CreateBprim(pxr::TfToken const &typeId, pxr::SdfPath const &bprimId) {
    if (typeId == pxr::HdPrimTypeTokens->renderBuffer)
        return new HdFLuxRenderBuffer(bprimId);
    return nullptr;
}

pxr::HdBprim *HdFLuxRenderDelegate::CreateFallbackBprim(pxr::TfToken const &typeId) {
    return CreateBprim(typeId, pxr::SdfPath::EmptyPath());
}

void HdFLuxRenderDelegate::DestroyBprim(pxr::HdBprim *bprim) { delete bprim; }

void HdFLuxRenderDelegate::CommitResources(pxr::HdChangeTracker *) try {
    HdFLuxCommitMaterials(*renderParam_);
    if (renderParam_->HasFailed())
        return;

    auto const context = renderParam_->GetContext();
    if (auto const version = GetRenderSettingsVersion(); settingsVersion_ != version) {
        settingsVersion_ = version;
        auto const capacity{getUnsignedSetting(
            *this, HdFLuxRenderSettingsTokens->wavefrontCapacity,
            flux::OptixHandler::defaultWavefrontCapacity, 1
        )};
        if (capacity != wavefrontCapacity_) {
            renderThread_.StopRender();
            renderParam_->GetHandler().setWavefrontCapacity(capacity);
            wavefrontCapacity_ = capacity;
        }

        syncIntegrator(*context);
        syncSampler(*context);
        schedule_ = makeSchedule(*this);
    }
    context->collectGarbage();
    if (context->getVersion() != renderParam_->GetHandler().getSyncedVersion()) {
        renderThread_.StopRender();
        // After the stop, the render thread reports no more failures.
        if (renderParam_->HasFailed())
            return;
        renderParam_->GetHandler().sync();
    }

    // It is the host's role to manually clear dirty state since multiple handlers might consume the
    // same context.
    context->clearDirty();
} catch (...) { renderParam_->ReportFailure(); }

bool HdFLuxRenderDelegate::IsPauseSupported() const { return true; }

bool HdFLuxRenderDelegate::Pause() {
    renderThread_.PauseRender();
    return true;
}

bool HdFLuxRenderDelegate::Resume() {
    renderThread_.ResumeRender();
    return true;
}

void HdFLuxRenderDelegate::syncIntegrator(flux::Context &context) const {
    auto const maxDepth = getUnsignedSetting(
        *this, HdFLuxRenderSettingsTokens->maxDepth, defaultIntegrator_.maxDepth
    );
    auto const rrDepth =
        getUnsignedSetting(*this, HdFLuxRenderSettingsTokens->rrDepth, defaultIntegrator_.rrDepth);
    auto const filterGlossy = getNonNegativeFloatSetting(
        *this, HdFLuxRenderSettingsTokens->filterGlossy, defaultIntegrator_.filterGlossy
    );
    auto const pathScheduling = getChoiceSetting(
        *this, HdFLuxRenderSettingsTokens->pathScheduling,
        {Tokens->megakernel, Tokens->ser, Tokens->wavefront}, Tokens->wavefront
    );
    bool const shaderReorder{pathScheduling == Tokens->ser};
    bool const wavefront{pathScheduling == Tokens->wavefront};
    auto const lightSampler = getChoiceSetting(
        *this, HdFLuxRenderSettingsTokens->lightSampler, {Tokens->power, Tokens->tree},
        toToken(defaultLightSampler_)
    );

    auto const integrator = context.getActiveIntegrator();
    if (auto const active = integrator->getImpl();
        active.maxDepth != maxDepth || active.rrDepth != rrDepth ||
        active.filterGlossy != filterGlossy || integrator->usesShaderReorder() != shaderReorder ||
        integrator->usesWavefront() != wavefront ||
        toToken(integrator->getLightSamplerType()) != lightSampler) {
        auto props = kira::Properties{};
        props.set("max_depth", maxDepth);
        props.set("rr_depth", rrDepth);
        props.set("filter_glossy", filterGlossy);
        props.set("shader_reorder", shaderReorder);
        props.set("wavefront", wavefront);
        props.set("light_sampler", lightSampler.GetString());
        context.setActiveIntegrator(context.create<flux::PathIntegrator>(props));
        context.remove(integrator->getContextId());
    }
}

void HdFLuxRenderDelegate::syncSampler(flux::Context &context) const {
    auto const name = getChoiceSetting(
        *this, HdFLuxRenderSettingsTokens->sampler,
        {Tokens->independent, Tokens->sobol, Tokens->q02m3, Tokens->z02m3}, toToken(defaultSampler_)
    );
    auto const sampleOffset = getUnsignedSetting(
        *this, HdFLuxRenderSettingsTokens->sampleOffset,
        static_cast<std::uint32_t>(defaultSampleOffset_)
    );

    auto const sampler = context.getActiveSampler();
    if (toToken(sampler->getType()) != name || sampler->getSampleOffset() != sampleOffset) {
        auto props = kira::Properties{};
        props.set("type", name.GetString());
        props.set("sample_offset", std::int64_t{sampleOffset});
        context.setActiveSampler(context.create<flux::Sampler>(props));
        context.remove(sampler->getContextId());
    }
}

pxr::HdAovDescriptor HdFLuxRenderDelegate::GetDefaultAovDescriptor(pxr::TfToken const &name) const {
    return HdFLuxGetAovDescriptor(name);
}

pxr::HdRenderSettingDescriptorList HdFLuxRenderDelegate::GetRenderSettingDescriptors() const {
    return {
        {.name = "Converged Samples Per Pixel",
         .key = pxr::HdRenderSettingsTokens->convergedSamplesPerPixel,
         .defaultValue = pxr::VtValue(HdFLuxDefaultConvergedSamplesPerPixel)},
        {.name = "Interactive Samples Per Launch",
         .key = HdFLuxRenderSettingsTokens->interactiveSamplesPerLaunch,
         .defaultValue = pxr::VtValue(HdFLuxDefaultInteractiveSamplesPerLaunch)},
        {.name = "Noise Threshold (Biased)",
         .key = HdFLuxRenderSettingsTokens->noiseThreshold,
         .defaultValue = pxr::VtValue(flux::AdaptiveSamplingSpec{}.noiseThreshold)},
        {.name = "Min Samples",
         .key = HdFLuxRenderSettingsTokens->minSamples,
         .defaultValue = pxr::VtValue(static_cast<int>(flux::AdaptiveSamplingSpec{}.minSamples))},
        {.name = "Max Depth",
         .key = HdFLuxRenderSettingsTokens->maxDepth,
         .defaultValue = pxr::VtValue(static_cast<int>(defaultIntegrator_.maxDepth))},
        {.name = "Russian Roulette Depth",
         .key = HdFLuxRenderSettingsTokens->rrDepth,
         .defaultValue = pxr::VtValue(static_cast<int>(defaultIntegrator_.rrDepth))},
        {.name = "Filter Glossy (Biased)",
         .key = HdFLuxRenderSettingsTokens->filterGlossy,
         .defaultValue = pxr::VtValue(defaultIntegrator_.filterGlossy)},
        {.name = "Sampler",
         .key = HdFLuxRenderSettingsTokens->sampler,
         .defaultValue = pxr::VtValue(toToken(defaultSampler_))},
        {.name = "Sample Offset",
         .key = HdFLuxRenderSettingsTokens->sampleOffset,
         .defaultValue = pxr::VtValue(static_cast<int>(defaultSampleOffset_))},
        {.name = "Light Sampler",
         .key = HdFLuxRenderSettingsTokens->lightSampler,
         .defaultValue = pxr::VtValue(toToken(defaultLightSampler_))},
        {.name = "Path Scheduling",
         .key = HdFLuxRenderSettingsTokens->pathScheduling,
         .defaultValue = pxr::VtValue(Tokens->wavefront)},
        {.name = "Wavefront Capacity (Paths)",
         .key = HdFLuxRenderSettingsTokens->wavefrontCapacity,
         .defaultValue =
             pxr::VtValue(static_cast<int>(flux::OptixHandler::defaultWavefrontCapacity))},
        {.name = "Denoise (Biased)",
         .key = HdFLuxRenderSettingsTokens->denoise,
         .defaultValue = pxr::VtValue(HdFLuxDefaultDenoise)},
        {.name = "Denoise Start Sample",
         .key = HdFLuxRenderSettingsTokens->denoiseStartSample,
         .defaultValue = pxr::VtValue(HdFLuxDefaultDenoiseStartSample)},
        {.name = "Launches Per Denoise",
         .key = HdFLuxRenderSettingsTokens->launchesPerDenoise,
         .defaultValue = pxr::VtValue(HdFLuxDefaultLaunchesPerDenoise)},
    };
}

pxr::VtDictionary HdFLuxRenderDelegate::GetRenderStats() const {
    pxr::VtDictionary stats;
    stats["rendererName"] = std::string{"FLux"};
    stats["percentDone"] = renderer_->GetPercentDone();
    stats["totalClockTime"] = renderer_->GetTotalClockTime();
    if (renderParam_->HasFailed())
        stats["huskErrorStatus"] = 1;
    return stats;
}

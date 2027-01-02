#include "flux/Hydra/RenderPass.h"

#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/tokens.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "flux/Hydra/AovMapping.h"
#include "flux/Hydra/RenderBuffer.h"
#include "flux/Hydra/RenderParam.h"
#include "flux/Hydra/Renderer.h"

PXR_NAMESPACE_USING_DIRECTIVE

HdFLuxRenderPass::HdFLuxRenderPass(
    pxr::HdRenderIndex *index, pxr::HdRprimCollection const &collection, HdFLuxRenderParam &param,
    HdFLuxRenderer &renderer, HdFLuxSampleSchedule const &schedule
)
    : pxr::HdRenderPass(index, collection), param_{param}, renderer_{renderer},
      schedule_{schedule} {}

bool HdFLuxRenderPass::IsConverged() const { return renderer_.IsConverged(); }

void HdFLuxRenderPass::_Execute(
    pxr::HdRenderPassStateSharedPtr const &renderPassState, pxr::TfTokenVector const &
) try {
    HdFLuxRenderSpec spec;
    std::vector<HdFLuxRenderer::Output> outputs;
    std::vector<std::string> warnings;

    for (auto const &binding : renderPassState->GetAovBindings()) {
        if (!binding.renderBuffer)
            continue;

        auto *const buffer = dynamic_cast<HdFLuxRenderBuffer *>(binding.renderBuffer);
        if (!buffer)
            throw std::invalid_argument(
                "HdFLuxRenderPass: an AOV buffer is not an HdFLuxRenderBuffer"
            );

        flux::Vec2u const resolution{buffer->GetWidth(), buffer->GetHeight()};

        // A buffer that was not allocated has no pixels to fill, but its converged state is set.
        if (resolution.x() == 0 || resolution.y() == 0) {
            outputs.push_back({buffer, flux::FilmChannels::None, binding.clearValue});
            continue;
        }

        auto channel = HdFLuxGetAovChannel(binding);
        if (channel == flux::FilmChannels::None) {
            warnings.push_back(
                pxr::TfStringPrintf(
                    "AOV %s is not rendered and keeps its clear value", binding.aovName.GetText()
                )
            );
        } else if (spec.channels == flux::FilmChannels::None) {
            spec.resolution = resolution;
        } else if (!(spec.resolution == resolution)) {
            channel = flux::FilmChannels::None;
            warnings.push_back(
                pxr::TfStringPrintf(
                    "AOV %s differs in size from the first AOV and is skipped",
                    binding.aovName.GetText()
                )
            );
        }

        spec.channels = spec.channels | channel;
        outputs.push_back({buffer, channel, binding.clearValue});
    }

    auto const *const camera = renderPassState->GetCamera();
    if (camera && camera->GetProjection() != pxr::HdCamera::Perspective) {
        warnings.emplace_back("An orthographic camera is not rendered");
    } else if (camera) {
        spec.view = HdFLuxRenderSpec::View{
            renderPassState->GetWorldToViewMatrix(), renderPassState->GetProjectionMatrix()
        };
    }

    if (warnings != warnings_) {
        for (auto const &warning : warnings)
            TF_WARN(warning);
        warnings_ = std::move(warnings);
    }

    renderer_.StartRender(spec, outputs, schedule_);
} catch (...) { param_.ReportFailure(); }

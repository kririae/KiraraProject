#pragma once

#include <pxr/base/tf/token.h>
#include <pxr/imaging/hd/renderPass.h>
#include <pxr/imaging/hd/renderPassState.h>

#include <string>
#include <vector>

class HdFLuxRenderer;
class HdFLuxRenderParam;
class HdFLuxSampleSchedule;

/// \brief The interface to execute the rendering pipeline of FLux from Hydra.
class HdFLuxRenderPass final : public pxr::HdRenderPass {
public:
    /// Each execution follows the current value of \p schedule.
    ///
    /// \pre The param, the renderer, and the schedule outlive the pass.
    HdFLuxRenderPass(
        pxr::HdRenderIndex *index, pxr::HdRprimCollection const &collection,
        HdFLuxRenderParam &param, HdFLuxRenderer &renderer, HdFLuxSampleSchedule const &schedule
    );

    bool IsConverged() const override;

private:
    void _Execute(
        pxr::HdRenderPassStateSharedPtr const &renderPassState, pxr::TfTokenVector const &renderTags
    ) override;

    HdFLuxRenderParam &param_;
    HdFLuxRenderer &renderer_;
    HdFLuxSampleSchedule const &schedule_;

    std::vector<std::string> warnings_;
};

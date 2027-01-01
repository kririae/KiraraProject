#include <gtest/gtest.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/plug/registry.h>
#include <pxr/imaging/cameraUtil/framing.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/cameraSchema.h>
#include <pxr/imaging/hd/dataSource.h>
#include <pxr/imaging/hd/engine.h>
#include <pxr/imaging/hd/instancedBySchema.h>
#include <pxr/imaging/hd/instancerTopologySchema.h>
#include <pxr/imaging/hd/light.h>
#include <pxr/imaging/hd/lightSchema.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
#include <pxr/imaging/hd/materialBindingsSchema.h>
#include <pxr/imaging/hd/materialConnectionSchema.h>
#include <pxr/imaging/hd/materialNetworkSchema.h>
#include <pxr/imaging/hd/materialNodeParameterSchema.h>
#include <pxr/imaging/hd/materialNodeSchema.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/imaging/hd/meshSchema.h>
#include <pxr/imaging/hd/meshTopologySchema.h>
#include <pxr/imaging/hd/overlayContainerDataSource.h>
#include <pxr/imaging/hd/pluginRenderDelegateUniqueHandle.h>
#include <pxr/imaging/hd/primvarSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderPass.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/rendererPluginRegistry.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/retainedSceneIndex.h>
#include <pxr/imaging/hd/rprim.h>
#include <pxr/imaging/hd/rprimCollection.h>
#include <pxr/imaging/hd/task.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/usd/sdf/assetPath.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "flux/Hydra/RenderParam.h"
#include "flux/Hydra/RenderSettings.h"
#include "flux/Integrator/PathIntegrator.h"
#include "flux/Scene/Context.h"
#include "flux/Tests/TestUtils.h"

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
constexpr int width{64};
constexpr int height{32};

SdfPath const cameraPath{"/cam"};
SdfPath const meshPath{"/mesh"};
SdfPath const lightPath{"/light"};
SdfPath const materialPath{"/material"};

/// Returns a perspective camera with \p transform.
HdContainerDataSourceHandle makeCamera(GfMatrix4d const &transform) {
    return HdRetainedContainerDataSource::New(
        HdCameraSchema::GetSchemaToken(),
        HdCameraSchema::Builder()
            .SetProjection(
                HdRetainedTypedSampledDataSource<TfToken>::New(HdCameraSchemaTokens->perspective)
            )
            .SetFocalLength(HdRetainedTypedSampledDataSource<float>::New(50.0F))
            .SetHorizontalAperture(HdRetainedTypedSampledDataSource<float>::New(20.955F))
            .SetVerticalAperture(HdRetainedTypedSampledDataSource<float>::New(15.2908F))
            .SetClippingRange(HdRetainedTypedSampledDataSource<GfVec2f>::New(GfVec2f{0.1F, 100.0F}))
            .Build(),
        HdXformSchema::GetSchemaToken(),
        HdXformSchema::Builder()
            .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(transform))
            .Build()
    );
}

/// Returns a perspective camera that looks down -Z from \p z.
HdContainerDataSourceHandle makeCamera(double z) {
    GfMatrix4d transform{1.0};
    transform.SetTranslate(GfVec3d{0.0, 0.0, z});
    return makeCamera(transform);
}

/// Returns a mesh of \p points, with the topology \p indices and \p counts.
HdContainerDataSourceHandle makeMesh(
    HdTypedSampledDataSource<VtVec3fArray>::Handle const &points,
    VtIntArray const &indices = VtIntArray{0, 1, 2, 3}, VtIntArray const &counts = VtIntArray{4}
) {
    return HdRetainedContainerDataSource::New(
        HdMeshSchema::GetSchemaToken(),
        HdMeshSchema::Builder()
            .SetTopology(
                HdMeshTopologySchema::Builder()
                    .SetFaceVertexCounts(HdRetainedTypedSampledDataSource<VtIntArray>::New(counts))
                    .SetFaceVertexIndices(
                        HdRetainedTypedSampledDataSource<VtIntArray>::New(indices)
                    )
                    .SetOrientation(
                        HdRetainedTypedSampledDataSource<TfToken>::New(
                            HdMeshTopologySchemaTokens->rightHanded
                        )
                    )
                    .Build()
            )
            .Build(),
        HdPrimvarsSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            HdPrimvarsSchemaTokens->points,
            HdPrimvarSchema::Builder()
                .SetPrimvarValue(points)
                .SetInterpolation(
                    HdPrimvarSchema::BuildInterpolationDataSource(HdPrimvarSchemaTokens->vertex)
                )
                .SetRole(HdPrimvarSchema::BuildRoleDataSource(HdPrimvarSchemaTokens->point))
                .Build()
        )
    );
}

HdContainerDataSourceHandle makeMesh(
    VtVec3fArray const &points, VtIntArray const &indices = VtIntArray{0, 1, 2, 3},
    VtIntArray const &counts = VtIntArray{4}
) {
    return makeMesh(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(points), indices, counts);
}

HdContainerDataSourceHandle withFaceVaryingNormals(
    HdContainerDataSourceHandle const &prim,
    HdTypedSampledDataSource<VtVec3fArray>::Handle const &normals
) {
    return HdOverlayContainerDataSource::New(
        HdRetainedContainerDataSource::New(
            HdPrimvarsSchema::GetSchemaToken(),
            HdRetainedContainerDataSource::New(
                HdPrimvarsSchemaTokens->normals,
                HdPrimvarSchema::Builder()
                    .SetPrimvarValue(normals)
                    .SetInterpolation(
                        HdPrimvarSchema::BuildInterpolationDataSource(
                            HdPrimvarSchemaTokens->faceVarying
                        )
                    )
                    .SetRole(HdPrimvarSchema::BuildRoleDataSource(HdPrimvarSchemaTokens->normal))
                    .Build()
            )
        ),
        prim
    );
}

/// Returns the 2x2 quad at z = 0 whose center is at x = \p x. It faces +Z.
VtVec3fArray makeQuad(float x) {
    return {
        GfVec3f{x - 1.0F, -1.0F, 0.0F},
        GfVec3f{x + 1.0F, -1.0F, 0.0F},
        GfVec3f{x + 1.0F, 1.0F, 0.0F},
        GfVec3f{x - 1.0F, 1.0F, 0.0F},
    };
}

HdContainerDataSourceHandle translateAlongX(HdContainerDataSourceHandle const &prim, double x) {
    GfMatrix4d transform{1.0};
    transform.SetTranslate(GfVec3d{x, 0.0, 0.0});

    return HdOverlayContainerDataSource::New(
        HdRetainedContainerDataSource::New(
            HdXformSchema::GetSchemaToken(),
            HdXformSchema::Builder()
                .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(transform))
                .Build()
        ),
        prim
    );
}

/// Returns \p prim bound to the material at \p materialPath.
HdContainerDataSourceHandle bindMaterial(HdContainerDataSourceHandle const &prim) {
    TfToken const purpose = HdMaterialBindingsSchemaTokens->allPurpose;
    HdDataSourceBaseHandle const binding =
        HdMaterialBindingSchema::Builder()
            .SetPath(HdRetainedTypedSampledDataSource<SdfPath>::New(materialPath))
            .Build();
    return HdOverlayContainerDataSource::New(
        HdRetainedContainerDataSource::New(
            HdMaterialBindingsSchema::GetSchemaToken(),
            HdMaterialBindingsSchema::BuildRetained(1, &purpose, &binding)
        ),
        prim
    );
}

HdContainerDataSourceHandle makeConnection(TfToken const &node, TfToken const &output) {
    return HdMaterialConnectionSchema::Builder()
        .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(node))
        .SetUpstreamNodeOutputName(HdRetainedTypedSampledDataSource<TfToken>::New(output))
        .Build();
}

template <typename Value> HdDataSourceBaseHandle makeParameter(Value const &value) {
    return HdMaterialNodeParameterSchema::Builder()
        .SetValue(HdRetainedTypedSampledDataSource<Value>::New(value))
        .Build();
}

/// Returns a material whose \c mtlx surface is a MaterialX surface of a diffuse BSDF without
/// roughness. Its color is a constant \p color, or the image of an asset path.
HdContainerDataSourceHandle makeMaterial(std::variant<GfVec3f, SdfAssetPath> const &color) {
    static TfToken const surfaceName{"surface"};
    static TfToken const diffuseName{"diffuse"};
    static TfToken const imageName{"image"};
    static TfToken const out{"out"};

    auto const *const constant = std::get_if<GfVec3f>(&color);

    HdDataSourceBaseHandle const diffuseConnection = makeConnection(diffuseName, out);
    HdDataSourceBaseHandle const imageConnection = makeConnection(imageName, out);

    auto diffuse = HdMaterialNodeSchema::Builder();
    diffuse.SetNodeIdentifier(
        HdRetainedTypedSampledDataSource<TfToken>::New(TfToken{"ND_oren_nayar_diffuse_bsdf"})
    );
    if (constant)
        diffuse.SetParameters(
            HdRetainedContainerDataSource::New(
                TfToken{"color"}, makeParameter(*constant), TfToken{"roughness"},
                makeParameter(0.0F)
            )
        );
    else
        diffuse
            .SetParameters(
                HdRetainedContainerDataSource::New(TfToken{"roughness"}, makeParameter(0.0F))
            )
            .SetInputConnections(
                HdRetainedContainerDataSource::New(
                    TfToken{"color"}, HdRetainedSmallVectorDataSource::New(1, &imageConnection)
                )
            );

    std::vector<TfToken> names{surfaceName, diffuseName};
    std::vector<HdDataSourceBaseHandle> nodes{
        HdMaterialNodeSchema::Builder()
            .SetNodeIdentifier(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken{"ND_surface"})
            )
            .SetInputConnections(
                HdRetainedContainerDataSource::New(
                    TfToken{"bsdf"}, HdRetainedSmallVectorDataSource::New(1, &diffuseConnection)
                )
            )
            .Build(),
        diffuse.Build()
    };
    if (!constant) {
        names.push_back(imageName);
        nodes.push_back(
            HdMaterialNodeSchema::Builder()
                .SetNodeIdentifier(
                    HdRetainedTypedSampledDataSource<TfToken>::New(TfToken{"ND_image_color3"})
                )
                .SetParameters(
                    HdRetainedContainerDataSource::New(
                        TfToken{"file"}, makeParameter(std::get<SdfAssetPath>(color))
                    )
                )
                .Build()
        );
    }

    return HdRetainedContainerDataSource::New(
        HdMaterialSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            TfToken{"mtlx"},
            HdMaterialNetworkSchema::Builder()
                .SetNodes(
                    HdRetainedContainerDataSource::New(names.size(), names.data(), nodes.data())
                )
                .SetTerminals(
                    HdRetainedContainerDataSource::New(
                        HdMaterialTerminalTokens->surface, makeConnection(surfaceName, out)
                    )
                )
                .Build()
        )
    );
}

/// Returns a material whose \c mtlx surface is a node that no MaterialX definition names. hdFLux
/// cannot generate its shader.
HdContainerDataSourceHandle makeUnsupportedMaterial() {
    static TfToken const surfaceName{"surface"};

    return HdRetainedContainerDataSource::New(
        HdMaterialSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            TfToken{"mtlx"},
            HdMaterialNetworkSchema::Builder()
                .SetNodes(
                    HdRetainedContainerDataSource::New(
                        surfaceName, HdMaterialNodeSchema::Builder()
                                         .SetNodeIdentifier(
                                             HdRetainedTypedSampledDataSource<TfToken>::New(
                                                 TfToken{"ND_unknown"}
                                             )
                                         )
                                         .Build()
                    )
                )
                .SetTerminals(
                    HdRetainedContainerDataSource::New(
                        HdMaterialTerminalTokens->surface,
                        makeConnection(surfaceName, TfToken{"surface"})
                    )
                )
                .Build()
        )
    );
}

/// Holds a value that the test can change after the scene read it.
template <typename Value> class Editable final : public HdTypedSampledDataSource<Value> {
public:
    using Time = HdSampledDataSource::Time;

    explicit Editable(Value value) : value_{std::move(value)} {}

    void set(Value value) { value_ = std::move(value); }

    VtValue GetValue(Time) override { return VtValue{value_}; }

    Value GetTypedValue(Time) override { return value_; }

    bool GetContributingSampleTimesForInterval(Time, Time, std::vector<Time> *) override {
        return false;
    }

private:
    Value value_;
};

/// Syncs, prepares, and executes one render pass, as testHdPrman does.
class DrawTask final : public HdTask {
public:
    DrawTask(HdRenderPassSharedPtr pass, HdRenderPassStateSharedPtr state)
        : HdTask{SdfPath::EmptyPath()}, pass_{std::move(pass)}, state_{std::move(state)} {}

    void Sync(HdSceneDelegate *, HdTaskContext *, HdDirtyBits *dirtyBits) override {
        pass_->Sync();
        *dirtyBits = HdChangeTracker::Clean;
    }

    void Prepare(HdTaskContext *, HdRenderIndex *index) override {
        state_->Prepare(index->GetResourceRegistry());
    }

    void Execute(HdTaskContext *) override { pass_->Execute(state_, tags_); }

    TfTokenVector const &GetRenderTags() const override { return tags_; }

private:
    HdRenderPassSharedPtr pass_;
    HdRenderPassStateSharedPtr state_;
    TfTokenVector tags_{HdRenderTagTokens->geometry};
};

/// Renders the camera of a retained scene through the FLux plugin into a color buffer, and a camera
/// depth buffer that keeps its clear value.
class RenderTests : public testing::Test {
protected:
    void SetUp() override {
        static std::once_flag registered;
        std::call_once(registered, [] {
            PlugRegistry::GetInstance().RegisterPlugins(HDFLUX_PLUGIN_PATH);
        });

        HdRenderSettingsMap settings;
        settings[HdRenderSettingsTokens->convergedSamplesPerPixel] = VtValue{8};
        settings[HdFLuxRenderSettingsTokens->interactiveSamplesPerLaunch] = VtValue{4};

        delegate_ = HdRendererPluginRegistry::GetInstance().CreateRenderDelegate(
            TfToken{"HdFLuxRendererPlugin"}, settings
        );
        ASSERT_TRUE(delegate_);

        scene_ = HdRetainedSceneIndex::New();
        scene_->AddPrims({{cameraPath, HdPrimTypeTokens->camera, makeCamera(5.0)}});

        index_.reset(HdRenderIndex::New(delegate_.Get(), HdDriverVector{}));
        index_->InsertSceneIndex(scene_, SdfPath::AbsoluteRootPath());

        buffer_ = static_cast<HdRenderBuffer *>(
            delegate_->CreateBprim(HdPrimTypeTokens->renderBuffer, SdfPath{"/color"})
        );
        ASSERT_TRUE(buffer_->Allocate({width, height, 1}, HdFormatFloat32Vec4, false));

        cameraDepthBuffer_ = static_cast<HdRenderBuffer *>(
            delegate_->CreateBprim(HdPrimTypeTokens->renderBuffer, SdfPath{"/cameraDepth"})
        );
        ASSERT_TRUE(cameraDepthBuffer_->Allocate({width, height, 1}, HdFormatFloat32, false));

        syncIndex();

        HdRenderPassAovBinding color;
        color.aovName = HdAovTokens->color;
        color.renderBuffer = buffer_;
        color.clearValue = VtValue{GfVec4f{0.0F}};

        HdRenderPassAovBinding cameraDepth;
        cameraDepth.aovName = HdAovTokens->cameraDepth;
        cameraDepth.renderBuffer = cameraDepthBuffer_;
        cameraDepth.clearValue = VtValue{1.0F};

        state_ = delegate_->CreateRenderPassState();
        state_->SetFraming(CameraUtilFraming{GfRect2i{GfVec2i{0}, width, height}});
        state_->SetAovBindings({color, cameraDepth});
        useCamera();

        pass_ = delegate_->CreateRenderPass(
            index_.get(),
            HdRprimCollection{HdTokens->geometry, HdReprSelector{HdReprTokens->smoothHull}}
        );
        tasks_ = {std::make_shared<DrawTask>(pass_, state_)};
    }

    void TearDown() override {
        if (delegate_ && index_) {
            EXPECT_FALSE(param().HasFailed());

            tasks_.clear();
            pass_.reset();
            destroyBuffer(buffer_);
            destroyBuffer(cameraDepthBuffer_);
            for (auto *const buffer : extraBuffers_)
                destroyBuffer(buffer);
        }
    }

    HdFLuxRenderParam &param() {
        return *static_cast<HdFLuxRenderParam *>(delegate_->GetRenderParam());
    }

    void execute() { engine_.Execute(index_.get(), &tasks_); }

    /// Finalizes and destroys a buffer, as the render index does.
    void destroyBuffer(HdRenderBuffer *buffer) {
        buffer->Finalize(delegate_->GetRenderParam());
        delegate_->DestroyBprim(buffer);
    }

    void syncIndex() {
        HdTaskSharedPtrVector noTasks;
        engine_.Execute(index_.get(), &noTasks);
    }

    void useCamera() {
        auto *const camera =
            static_cast<HdCamera const *>(index_->GetSprim(HdPrimTypeTokens->camera, cameraPath));
        ASSERT_TRUE(camera);
        state_->SetCamera(camera);
    }

    /// Replaces the camera transform. Adding the prim again does not dirty the camera.
    void setCamera(GfMatrix4d const &transform) {
        scene_->AddPrims({{cameraPath, HdPrimTypeTokens->camera, makeCamera(transform)}});
        scene_->DirtyPrims({{cameraPath, HdXformSchema::GetDefaultLocator()}});
        syncIndex();
        useCamera();
    }

    /// Moves the camera along Z.
    void moveCamera(double z) {
        GfMatrix4d transform{1.0};
        transform.SetTranslate(GfVec3d{0.0, 0.0, z});
        setCamera(transform);
    }

    /// Binds a new, unallocated buffer to \p aovName besides the bound ones.
    HdRenderBuffer *bindBuffer(TfToken const &aovName) {
        auto *const buffer = static_cast<HdRenderBuffer *>(delegate_->CreateBprim(
            HdPrimTypeTokens->renderBuffer, SdfPath{"/" + aovName.GetString()}
        ));
        extraBuffers_.push_back(buffer);

        HdRenderPassAovBinding binding;
        binding.aovName = aovName;
        binding.renderBuffer = buffer;

        auto bindings = state_->GetAovBindings();
        bindings.push_back(binding);
        state_->SetAovBindings(bindings);
        return buffer;
    }

    /// Binds an allocated normal buffer and returns it.
    HdRenderBuffer *bindNormal() {
        auto *const buffer = bindBuffer(HdAovTokens->normal);
        EXPECT_TRUE(buffer->Allocate({width, height, 1}, HdFormatFloat32Vec3, false));
        return buffer;
    }

    /// Binds an allocated albedo buffer and returns it.
    HdRenderBuffer *bindAlbedo() {
        auto *const buffer = bindBuffer(TfToken{"albedo"});
        EXPECT_TRUE(buffer->Allocate({width, height, 1}, HdFormatFloat32Vec3, false));
        return buffer;
    }

    /// Executes until the pass converges, and checks that the buffer is flagged converged too.
    void executeToConvergence() {
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
        do {
            execute();
        } while (!pass_->IsConverged() && std::chrono::steady_clock::now() < deadline);

        EXPECT_TRUE(pass_->IsConverged());
        EXPECT_TRUE(buffer_->IsConverged());
    }

    HdPluginRenderDelegateUniqueHandle delegate_;
    HdRetainedSceneIndexRefPtr scene_;
    std::unique_ptr<HdRenderIndex> index_;
    HdRenderBuffer *buffer_{nullptr};
    HdRenderBuffer *cameraDepthBuffer_{nullptr};
    std::vector<HdRenderBuffer *> extraBuffers_;
    HdRenderPassStateSharedPtr state_;
    HdRenderPassSharedPtr pass_;
    HdTaskSharedPtrVector tasks_;
    HdEngine engine_;
};
} // namespace

TEST_F(RenderTests, ConvergesAtTheBufferSize) {
    auto *const unallocated = bindBuffer(HdAovTokens->primId);

    executeToConvergence();
    EXPECT_TRUE(unallocated->IsConverged());

    // The buffer was cleared to alpha 0, and a rendered pixel is opaque.
    ASSERT_EQ(buffer_->GetWidth(), width);
    ASSERT_EQ(buffer_->GetHeight(), height);
    auto const *const pixels = static_cast<float const *>(buffer_->Map());
    for (int pixel = 0; pixel < width * height; ++pixel)
        ASSERT_EQ(pixels[4 * pixel + 3], 1.0F) << "pixel " << pixel;
    buffer_->Unmap();

    // The camera depth is not rendered, so it holds its clear value.
    auto const *const depths = static_cast<float const *>(cameraDepthBuffer_->Map());
    for (int pixel = 0; pixel < width * height; ++pixel)
        ASSERT_EQ(depths[pixel], 1.0F) << "pixel " << pixel;
    cameraDepthBuffer_->Unmap();
}

TEST_F(RenderTests, RestartsWhenTheBufferIsResized) {
    executeToConvergence();

    ASSERT_TRUE(buffer_->Allocate({width / 2, height / 2, 1}, HdFormatFloat32Vec4, false));

    executeToConvergence();
}

TEST_F(RenderTests, WritesTheImageIntoANewBufferThatReplacesTheBoundOne) {
    executeToConvergence();

    destroyBuffer(buffer_);
    buffer_ = static_cast<HdRenderBuffer *>(
        delegate_->CreateBprim(HdPrimTypeTokens->renderBuffer, SdfPath{"/color"})
    );
    ASSERT_TRUE(buffer_->Allocate({width, height, 1}, HdFormatFloat32Vec4, false));

    auto bindings = state_->GetAovBindings();
    bindings[0].renderBuffer = buffer_;
    state_->SetAovBindings(bindings);

    executeToConvergence();

    auto const *const pixels = static_cast<float const *>(buffer_->Map());
    for (int pixel = 0; pixel < width * height; ++pixel)
        ASSERT_EQ(pixels[4 * pixel + 3], 1.0F) << "pixel " << pixel;
    buffer_->Unmap();
}

TEST_F(RenderTests, RendersNothingForAZeroTargetAfterTheImageWasRendered) {
    executeToConvergence();

    destroyBuffer(buffer_);
    buffer_ = static_cast<HdRenderBuffer *>(
        delegate_->CreateBprim(HdPrimTypeTokens->renderBuffer, SdfPath{"/color"})
    );
    ASSERT_TRUE(buffer_->Allocate({width, height, 1}, HdFormatFloat32Vec4, false));

    auto bindings = state_->GetAovBindings();
    bindings[0].renderBuffer = buffer_;
    state_->SetAovBindings(bindings);

    delegate_->SetRenderSetting(HdRenderSettingsTokens->convergedSamplesPerPixel, VtValue{0});
    moveCamera(6.0);

    executeToConvergence();

    // The buffer holds its clear value, alpha 0, and not the old image.
    auto const *const pixels = static_cast<float const *>(buffer_->Map());
    for (int pixel = 0; pixel < width * height; ++pixel)
        ASSERT_EQ(pixels[4 * pixel + 3], 0.0F) << "pixel " << pixel;
    buffer_->Unmap();
}

TEST_F(RenderTests, AppliesAChangedClearValueToABufferThatShowsNoImage) {
    executeToConvergence();

    auto bindings = state_->GetAovBindings();
    bindings[1].clearValue = VtValue{0.5F};
    state_->SetAovBindings(bindings);

    executeToConvergence();

    auto const *const depths = static_cast<float const *>(cameraDepthBuffer_->Map());
    for (int pixel = 0; pixel < width * height; ++pixel)
        ASSERT_EQ(depths[pixel], 0.5F) << "pixel " << pixel;
    cameraDepthBuffer_->Unmap();
}

namespace {
/// Returns the vector that \p buffer holds at \p column of the center row.
GfVec3f vectorAt(HdRenderBuffer *buffer, int column) {
    auto const *const pixels = static_cast<GfVec3f const *>(buffer->Map());
    auto const vector = pixels[(height / 2) * width + column];
    buffer->Unmap();
    return vector;
}

GfVec3f centerNormal(HdRenderBuffer *buffer) { return vectorAt(buffer, width / 2); }
} // namespace

TEST_F(RenderTests, WritesTheNormalOfAMeshThatCoversThePixel) {
    auto *const normal = bindNormal();
    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(0.0F))}});

    executeToConvergence();

    EXPECT_NEAR(centerNormal(normal)[2], 1.0F, 1e-4F);
}

TEST_F(RenderTests, WritesTheClipDepthOfTheHitsAndTheFarPlaneWhereNothingIsHit) {
    auto *const depth = bindBuffer(HdAovTokens->depth);
    ASSERT_TRUE(depth->Allocate({width, height, 1}, HdFormatFloat32, false));
    // The quad covers the right half of the view from x = 0.5 and lies 5 in front of the camera, so
    // the edge at x = 0.5 runs through pixels that only some samples hit.
    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(1.5F))}});

    executeToConvergence();

    auto const ndc = state_->GetProjectionMatrix().Transform(GfVec3d{0.0, 0.0, -5.0})[2];
    auto const quadDepth = static_cast<float>(ndc * 0.5 + 0.5);
    auto const *const depths = static_cast<float const *>(depth->Map());
    EXPECT_EQ(depths[(height / 2) * width + width / 2], 1.0F);
    EXPECT_NEAR(depths[(height / 2) * width + width - 1], quadDepth, 1e-6F);
    for (int pixel = 0; pixel < width * height; ++pixel) {
        if (depths[pixel] == 1.0F)
            continue;
        ASSERT_NEAR(depths[pixel], quadDepth, 1e-6F) << "pixel " << pixel;
    }
    depth->Unmap();
}

TEST_F(RenderTests, ScalesClipDepthByTheWorldToViewTransform) {
    auto *const depth = bindBuffer(HdAovTokens->depth);
    ASSERT_TRUE(depth->Allocate({width, height, 1}, HdFormatFloat32, false));
    // Rotated +90 degrees around Y and scaled by 0.01 at x = 0.5, looking along -X at the x = 0
    // quad so view z is -50 while worldToView[2][2] is 0.
    setCamera(
        GfMatrix4d{
            0.0, 0.0, -0.01, 0.0, 0.0, 0.01, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0
        }
    );
    scene_->AddPrims({
        {meshPath, HdPrimTypeTokens->mesh,
         makeMesh(
             VtVec3fArray{
                 {0.0F, -1.0F, 1.0F}, {0.0F, -1.0F, -1.0F}, {0.0F, 1.0F, -1.0F}, {0.0F, 1.0F, 1.0F}
             }
         )},
    });

    executeToConvergence();

    auto const viewProj = state_->GetWorldToViewMatrix() * state_->GetProjectionMatrix();
    auto const expected =
        static_cast<float>(viewProj.Transform(GfVec3d{0.0, 0.0, 0.0})[2] * 0.5 + 0.5);
    auto const *const depths = static_cast<float const *>(depth->Map());
    EXPECT_NEAR(depths[(height / 2) * width + width / 2], expected, 1e-6F);
    depth->Unmap();
}

TEST_F(RenderTests, WritesThePrimIdAndTheInstanceIdOfTheHitsAndMinusOneWhereNothingIsHit) {
    auto *const primId = bindBuffer(HdAovTokens->primId);
    auto *const instanceId = bindBuffer(HdAovTokens->instanceId);
    ASSERT_TRUE(primId->Allocate({width, height, 1}, HdFormatInt32, false));
    ASSERT_TRUE(instanceId->Allocate({width, height, 1}, HdFormatInt32, false));
    SdfPath const leftPath{"/left"};
    scene_->AddPrims(
        {{leftPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(-1.5F))},
         {meshPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(1.5F))}}
    );

    executeToConvergence();

    auto const leftPrimId = index_->GetRprim(leftPath)->GetPrimId();
    auto const rightPrimId = index_->GetRprim(meshPath)->GetPrimId();
    ASSERT_NE(leftPrimId, rightPrimId);
    auto const *const primIds = static_cast<std::int32_t const *>(primId->Map());
    auto const *const instanceIds = static_cast<std::int32_t const *>(instanceId->Map());
    auto const row = (height / 2) * width;
    EXPECT_EQ(primIds[row], leftPrimId);
    EXPECT_EQ(primIds[row + width - 1], rightPrimId);
    EXPECT_EQ(primIds[row + width / 2], -1);
    EXPECT_EQ(instanceIds[row], -1);
    EXPECT_EQ(instanceIds[row + width - 1], -1);
    EXPECT_EQ(instanceIds[row + width / 2], -1);
    primId->Unmap();
    instanceId->Unmap();
}

TEST_F(RenderTests, MovesTheHitWhenOnlyThePointsChange) {
    auto *const normal = bindNormal();
    auto const points = std::make_shared<Editable<VtVec3fArray>>(makeQuad(0.0F));
    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, makeMesh(points)}});
    executeToConvergence();
    EXPECT_NEAR(centerNormal(normal)[2], 1.0F, 1e-4F);

    points->set(makeQuad(1.5F));
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetPointsLocator()}});
    executeToConvergence();

    EXPECT_NEAR(vectorAt(normal, 48)[2], 1.0F, 1e-4F);
    EXPECT_EQ(centerNormal(normal), GfVec3f{0.0F});
}

TEST_F(RenderTests, RendersTheNewNormalsWhenOnlyTheNormalsChange) {
    auto *const normal = bindNormal();
    auto const normals =
        std::make_shared<Editable<VtVec3fArray>>(VtVec3fArray(4, GfVec3f{0.0F, 0.6F, 0.8F}));
    // No face uses the first point, so the normals have no value at the index of the last one.
    auto points = makeQuad(0.0F);
    points.insert(points.cbegin(), GfVec3f{0.0F});
    scene_->AddPrims(
        {{meshPath, HdPrimTypeTokens->mesh,
          withFaceVaryingNormals(makeMesh(points, VtIntArray{1, 2, 3, 4}), normals)}}
    );
    executeToConvergence();
    EXPECT_NEAR(centerNormal(normal)[1], 0.6F, 1e-4F);
    EXPECT_NEAR(centerNormal(normal)[2], 0.8F, 1e-4F);

    normals->set(VtVec3fArray(4, GfVec3f{0.6F, 0.0F, 0.8F}));
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetNormalsLocator()}});
    executeToConvergence();

    EXPECT_NEAR(centerNormal(normal)[0], 0.6F, 1e-4F);
    EXPECT_NEAR(centerNormal(normal)[2], 0.8F, 1e-4F);
}

TEST_F(RenderTests, RendersAMeshThatGetsPointsAfterItHadNone) {
    auto *const normal = bindNormal();
    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, makeMesh(VtVec3fArray{})}});
    executeToConvergence();
    EXPECT_EQ(centerNormal(normal), GfVec3f{0.0F});

    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(0.0F))}});
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetDefaultLocator()}});
    executeToConvergence();

    EXPECT_NEAR(centerNormal(normal)[2], 1.0F, 1e-4F);
}

TEST_F(RenderTests, LeavesTheBackgroundWhenTheMeshIsRemoved) {
    auto *const normal = bindNormal();
    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(0.0F))}});
    executeToConvergence();

    scene_->RemovePrims({{meshPath}});
    executeToConvergence();

    EXPECT_EQ(centerNormal(normal), GfVec3f{0.0F});
}

namespace {
constexpr float fallbackAlbedo{0.18F};

GfVec3f const red{0.75F, 0.25F, 0.0F};
GfVec3f const green{0.0F, 0.5F, 0.25F};

void expectFallbackAlbedo(GfVec3f const &albedo) {
    for (int component = 0; component < 3; ++component)
        EXPECT_EQ(albedo[component], fallbackAlbedo);
}
} // namespace

TEST_F(RenderTests, ShadesAMeshWithoutMaterialWithTheFallback) {
    auto *const albedo = bindAlbedo();
    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(0.0F))}});

    executeToConvergence();

    expectFallbackAlbedo(vectorAt(albedo, width / 2));
}

TEST_F(RenderTests, RendersTheNewValueWhenOnlyAMaterialValueChanges) {
    auto *const albedo = bindAlbedo();
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material, makeMaterial(red)},
         {meshPath, HdPrimTypeTokens->mesh, bindMaterial(makeMesh(makeQuad(0.0F)))}}
    );
    executeToConvergence();
    EXPECT_EQ(vectorAt(albedo, width / 2), red);

    scene_->AddPrims({{materialPath, HdPrimTypeTokens->material, makeMaterial(green)}});
    scene_->DirtyPrims({{materialPath, HdMaterialSchema::GetDefaultLocator()}});
    executeToConvergence();

    EXPECT_EQ(vectorAt(albedo, width / 2), green);
}

TEST_F(RenderTests, RendersTheImageAtTheResolvedPathOfAnAssetPath) {
    auto const imagePath = std::filesystem::path{HDFLUX_TEST_OUTPUT_DIR} / "image.exr";
    auto const pixel = std::array{0.5F, 0.25F, 0.75F};
    flux::test::writeFloatImage(
        imagePath, pixel, {1, 1}, std::array<std::string_view, 3>{"R", "G", "B"}
    );

    auto *const albedo = bindAlbedo();
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material,
          makeMaterial(SdfAssetPath{"authored/missing.exr", imagePath.string()})},
         {meshPath, HdPrimTypeTokens->mesh, bindMaterial(makeMesh(makeQuad(0.0F)))}}
    );

    executeToConvergence();

    EXPECT_EQ(vectorAt(albedo, width / 2), GfVec3f(pixel[0], pixel[1], pixel[2]));
}

TEST_F(RenderTests, DoesNotReadTheAuthoredPathOfAnAssetThatDoesNotResolve) {
    auto const imagePath = std::filesystem::path{HDFLUX_TEST_OUTPUT_DIR} / "unresolved.exr";
    auto const pixel = std::array{0.5F, 0.25F, 0.75F};
    flux::test::writeFloatImage(
        imagePath, pixel, {1, 1}, std::array<std::string_view, 3>{"R", "G", "B"}
    );

    auto *const albedo = bindAlbedo();
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material,
          makeMaterial(SdfAssetPath{imagePath.string(), ""})},
         {meshPath, HdPrimTypeTokens->mesh, bindMaterial(makeMesh(makeQuad(0.0F)))}}
    );

    executeToConvergence();

    EXPECT_EQ(vectorAt(albedo, width / 2), GfVec3f{0.0F});
}

TEST_F(RenderTests, RendersTheFallbackOnlyWhileTheShaderOfTheMaterialCannotBeGenerated) {
    auto *const albedo = bindAlbedo();
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material, makeUnsupportedMaterial()},
         {meshPath, HdPrimTypeTokens->mesh, bindMaterial(makeMesh(makeQuad(0.0F)))}}
    );
    executeToConvergence();
    expectFallbackAlbedo(vectorAt(albedo, width / 2));

    scene_->AddPrims({{materialPath, HdPrimTypeTokens->material, makeMaterial(red)}});
    scene_->DirtyPrims({{materialPath, HdMaterialSchema::GetDefaultLocator()}});
    executeToConvergence();
    EXPECT_EQ(vectorAt(albedo, width / 2), red);

    scene_->AddPrims({{materialPath, HdPrimTypeTokens->material, makeUnsupportedMaterial()}});
    scene_->DirtyPrims({{materialPath, HdMaterialSchema::GetDefaultLocator()}});
    executeToConvergence();

    expectFallbackAlbedo(vectorAt(albedo, width / 2));
}

TEST_F(RenderTests, KeepsTheMaterialOfAMeshThatLosesItsPointsAndGetsThemAgain) {
    auto *const albedo = bindAlbedo();
    auto const points = std::make_shared<Editable<VtVec3fArray>>(makeQuad(0.0F));
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material, makeMaterial(red)},
         {meshPath, HdPrimTypeTokens->mesh, bindMaterial(makeMesh(points))}}
    );
    executeToConvergence();
    EXPECT_EQ(vectorAt(albedo, width / 2), red);

    points->set(VtVec3fArray{});
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetPointsLocator()}});
    executeToConvergence();
    EXPECT_EQ(vectorAt(albedo, width / 2), GfVec3f{0.0F});

    points->set(makeQuad(0.0F));
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetPointsLocator()}});
    executeToConvergence();

    EXPECT_EQ(vectorAt(albedo, width / 2), red);
}

TEST_F(RenderTests, KeepsRenderingWhenTheMeshContentIsInvalid) {
    struct Topology {
        VtIntArray indices;
        VtIntArray counts;
    };
    auto *const normal = bindNormal();

    for (auto const &[indices, counts] : {
             Topology{{0, 1, 2, 5}, {4}},
             Topology{{0, 1, 2, 3}, {-1, 5}},
             Topology{{}, {4}},
         }) {
        scene_->AddPrims(
            {{meshPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(0.0F), indices, counts)}}
        );

        executeToConvergence();

        EXPECT_EQ(centerNormal(normal), GfVec3f{0.0F}) << indices << ' ' << counts;
    }
}

TEST_F(RenderTests, KeepsTheTransformOfAMeshThatLosesItsPointsAndGetsThemAgain) {
    auto *const normal = bindNormal();
    auto const points = std::make_shared<Editable<VtVec3fArray>>(makeQuad(0.0F));
    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, translateAlongX(makeMesh(points), 1.5)}});
    executeToConvergence();
    EXPECT_NEAR(vectorAt(normal, 48)[2], 1.0F, 1e-4F);
    EXPECT_EQ(centerNormal(normal), GfVec3f{0.0F});

    points->set(VtVec3fArray{});
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetPointsLocator()}});
    executeToConvergence();
    EXPECT_EQ(vectorAt(normal, 48), GfVec3f{0.0F});

    points->set(makeQuad(0.0F));
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetPointsLocator()}});
    executeToConvergence();

    EXPECT_NEAR(vectorAt(normal, 48)[2], 1.0F, 1e-4F);
    EXPECT_EQ(centerNormal(normal), GfVec3f{0.0F});
}

namespace {
/// It emits toward +Z. It authors \c inputs:karma:light:renderlightgeo only if
/// \p renderLightGeometry is true.
HdContainerDataSourceHandle makeRectLight(
    float size, double scale, bool renderLightGeometry,
    HdTypedSampledDataSource<bool>::Handle const &normalize
) {
    return HdRetainedContainerDataSource::New(
        HdLightSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            HdLightTokens->width, HdRetainedTypedSampledDataSource<float>::New(size),
            HdLightTokens->height, HdRetainedTypedSampledDataSource<float>::New(size),
            HdLightTokens->normalize, normalize, TfToken{"inputs:karma:light:renderlightgeo"},
            renderLightGeometry ? HdRetainedTypedSampledDataSource<bool>::New(true) : nullptr
        ),
        HdXformSchema::GetSchemaToken(),
        HdXformSchema::Builder()
            .SetMatrix(
                HdRetainedTypedSampledDataSource<GfMatrix4d>::New(
                    GfMatrix4d{GfVec4d{-scale, scale, -scale, 1.0}}
                )
            )
            .Build()
    );
}

float centerChannel(HdRenderBuffer *buffer, int channel) {
    auto const *const pixels = static_cast<float const *>(buffer->Map());
    auto const value = pixels[4 * ((height / 2) * width + width / 2) + channel];
    buffer->Unmap();
    return value;
}
} // namespace

TEST_F(RenderTests, DividesTheRadianceOfAnEditedNormalizedLightByItsNewArea) {
    auto const normalize = std::make_shared<Editable<bool>>(true);
    scene_->AddPrims(
        {{lightPath, HdPrimTypeTokens->rectLight, makeRectLight(1.0F, 1.0, false, normalize)}}
    );
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 0.0F);

    scene_->AddPrims(
        {{lightPath, HdPrimTypeTokens->rectLight, makeRectLight(1.0F, 1.0, true, normalize)}}
    );
    scene_->DirtyPrims({{lightPath, HdLightSchema::GetDefaultLocator()}});
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 1.0F);

    scene_->AddPrims(
        {{lightPath, HdPrimTypeTokens->rectLight, makeRectLight(2.0F, 2.0, true, normalize)}}
    );
    scene_->DirtyPrims(
        {{lightPath, HdLightSchema::GetDefaultLocator()},
         {lightPath, HdXformSchema::GetDefaultLocator()}}
    );
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 0.0625F);

    normalize->set(false);
    scene_->DirtyPrims({{lightPath, HdLightSchema::GetDefaultLocator()}});
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 1.0F);

    normalize->set(true);
    scene_->DirtyPrims({{lightPath, HdLightSchema::GetDefaultLocator()}});
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 0.0625F);

    // Without its transform, the light emits toward -Z. The camera sees through it, and the light
    // still lights the receiver behind it.
    auto receiver = makeQuad(0.0F);
    for (auto &point : receiver)
        point[2] = -2.0F;
    scene_->AddPrims(
        {{meshPath, HdPrimTypeTokens->mesh, makeMesh(receiver)},
         {lightPath, HdPrimTypeTokens->rectLight,
          translateAlongX(makeRectLight(1.0F, 1.0, false, normalize), 0.0)}}
    );
    scene_->DirtyPrims(
        {{lightPath, HdLightSchema::GetDefaultLocator()},
         {lightPath, HdXformSchema::GetDefaultLocator()}}
    );
    executeToConvergence();
    EXPECT_GT(centerChannel(buffer_, 0), 0.0F);
}

TEST_F(RenderTests, HidesAndRestoresAreaLightsWithTheirInstancer) {
    SdfPath const instancerPath{"/instancer"};
    auto const visible = std::make_shared<Editable<bool>>(true);
    HdDataSourceBaseHandle const indices =
        HdRetainedTypedSampledDataSource<VtIntArray>::New(VtIntArray{0, 1});
    using Paths = HdRetainedTypedSampledDataSource<VtArray<SdfPath>>;
    auto const topology = HdInstancerTopologySchema::Builder()
                              .SetPrototypes(Paths::New(VtArray<SdfPath>{lightPath}))
                              .SetInstanceIndices(HdRetainedSmallVectorDataSource::New(1, &indices))
                              .Build();

    VtMatrix4dArray const transforms{
        GfMatrix4d{}.SetTranslate(GfVec3d{-0.75, 0.0, 0.0}),
        GfMatrix4d{}.SetScale(0.5).SetTranslateOnly(GfVec3d{0.75, 0.0, 0.0}),
    };
    auto const instanceTransforms =
        HdPrimvarSchema::Builder()
            .SetInterpolation(
                HdPrimvarSchema::BuildInterpolationDataSource(HdPrimvarSchemaTokens->instance)
            )
            .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtMatrix4dArray>::New(transforms))
            .Build();
    auto const instancer = HdRetainedContainerDataSource::New(
        HdInstancerTopologySchema::GetSchemaToken(), topology, HdVisibilitySchema::GetSchemaToken(),
        HdVisibilitySchema::Builder().SetVisibility(visible).Build(),
        HdPrimvarsSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            HdInstancerTokens->instanceTransforms, instanceTransforms
        )
    );
    auto const light = HdOverlayContainerDataSource::New(
        HdRetainedContainerDataSource::New(
            HdInstancedBySchema::GetSchemaToken(),
            HdInstancedBySchema::Builder()
                .SetPaths(Paths::New(VtArray<SdfPath>{instancerPath}))
                .Build()
        ),
        makeRectLight(1.0F, 1.0, true, HdRetainedTypedSampledDataSource<bool>::New(true))
    );
    scene_->AddPrims(
        {{instancerPath, HdPrimTypeTokens->instancer, instancer},
         {lightPath, HdPrimTypeTokens->rectLight, light}}
    );

    auto const expectRadiance = [&](float left, float right) {
        executeToConvergence();
        auto const *const pixels = static_cast<float const *>(buffer_->Map());
        auto const row = (height / 2) * width;
        EXPECT_EQ(pixels[4 * (row + width / 4)], left);
        EXPECT_EQ(pixels[4 * (row + 3 * width / 4)], right);
        buffer_->Unmap();
    };
    expectRadiance(1.0F, 4.0F);
    visible->set(false);
    scene_->DirtyPrims({{instancerPath, HdVisibilitySchema::GetDefaultLocator()}});
    expectRadiance(0.0F, 0.0F);
    visible->set(true);
    scene_->DirtyPrims({{instancerPath, HdVisibilitySchema::GetDefaultLocator()}});
    expectRadiance(1.0F, 4.0F);
}

namespace {
/// Returns a material whose \c mtlx surface is MaterialX's \c UsdPreviewSurface with the emissive
/// color \p emissiveColor, or with the default one if it is empty.
HdContainerDataSourceHandle makePreviewSurface(std::optional<GfVec3f> const &emissiveColor) {
    static TfToken const surfaceName{"surface"};

    auto surface = HdMaterialNodeSchema::Builder();
    surface.SetNodeIdentifier(
        HdRetainedTypedSampledDataSource<TfToken>::New(
            TfToken{"ND_UsdPreviewSurface_surfaceshader"}
        )
    );
    if (emissiveColor)
        surface.SetParameters(
            HdRetainedContainerDataSource::New(
                TfToken{"emissiveColor"}, makeParameter(*emissiveColor)
            )
        );

    return HdRetainedContainerDataSource::New(
        HdMaterialSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            TfToken{"mtlx"},
            HdMaterialNetworkSchema::Builder()
                .SetNodes(HdRetainedContainerDataSource::New(surfaceName, surface.Build()))
                .SetTerminals(
                    HdRetainedContainerDataSource::New(
                        HdMaterialTerminalTokens->surface,
                        makeConnection(surfaceName, TfToken{"surface"})
                    )
                )
                .Build()
        )
    );
}
} // namespace

TEST_F(RenderTests, FollowsEditsThatGiveAMaterialEmissionAndTakeItAway) {
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material, makePreviewSurface({})},
         {meshPath, HdPrimTypeTokens->mesh, bindMaterial(makeMesh(makeQuad(0.0F)))}}
    );
    executeToConvergence();
    for (int channel = 0; channel < 3; ++channel)
        EXPECT_EQ(centerChannel(buffer_, channel), 0.0F);

    GfVec3f const emissiveColor{0.5F, 0.25F, 1.0F};
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material, makePreviewSurface(emissiveColor)}}
    );
    scene_->DirtyPrims({{materialPath, HdMaterialSchema::GetDefaultLocator()}});
    executeToConvergence();
    for (int channel = 0; channel < 3; ++channel)
        EXPECT_EQ(centerChannel(buffer_, channel), emissiveColor[channel]);

    scene_->AddPrims({{materialPath, HdPrimTypeTokens->material, makePreviewSurface({})}});
    scene_->DirtyPrims({{materialPath, HdMaterialSchema::GetDefaultLocator()}});
    executeToConvergence();

    for (int channel = 0; channel < 3; ++channel)
        EXPECT_EQ(centerChannel(buffer_, channel), 0.0F);
}

namespace {
HdContainerDataSourceHandle makeDomeLight(std::string const &file, bool visible) {
    return HdRetainedContainerDataSource::New(
        HdLightSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            HdLightTokens->textureFile,
            HdRetainedTypedSampledDataSource<SdfAssetPath>::New(SdfAssetPath{file})
        ),
        HdVisibilitySchema::GetSchemaToken(),
        HdVisibilitySchema::Builder()
            .SetVisibility(HdRetainedTypedSampledDataSource<bool>::New(visible))
            .Build()
    );
}
} // namespace

TEST_F(RenderTests, LeavesTheBackgroundWhenTheDomeLightIsHidden) {
    scene_->AddPrims({{lightPath, HdPrimTypeTokens->domeLight, makeDomeLight("", true)}});
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 1.0F);

    scene_->AddPrims({{lightPath, HdPrimTypeTokens->domeLight, makeDomeLight("", false)}});
    scene_->DirtyPrims({{lightPath, HdVisibilitySchema::GetDefaultLocator()}});
    executeToConvergence();

    EXPECT_EQ(centerChannel(buffer_, 0), 0.0F);
}

TEST_F(RenderTests, LeavesTheBackgroundWhenTheDomeLightIsRemoved) {
    scene_->AddPrims({{lightPath, HdPrimTypeTokens->domeLight, makeDomeLight("", true)}});
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 1.0F);

    scene_->RemovePrims({{lightPath}});
    executeToConvergence();

    EXPECT_EQ(centerChannel(buffer_, 0), 0.0F);
}

TEST_F(RenderTests, SchedulesShaderReorderingAndWavefrontByTheSetting) {
    auto const &key{HdFLuxRenderSettingsTokens->pathScheduling};
    auto const context{param().GetContext()};
    EXPECT_EQ(delegate_->GetRenderSetting(key), VtValue{TfToken{"wavefront"}});
    EXPECT_FALSE(context->getActiveIntegrator()->usesShaderReorder());
    EXPECT_TRUE(context->getActiveIntegrator()->usesWavefront());

    delegate_->SetRenderSetting(key, VtValue{TfToken{"ser"}});
    syncIndex();
    EXPECT_TRUE(context->getActiveIntegrator()->usesShaderReorder());
    EXPECT_FALSE(context->getActiveIntegrator()->usesWavefront());

    delegate_->SetRenderSetting(key, VtValue{std::string{"wavefront"}});
    syncIndex();
    EXPECT_FALSE(context->getActiveIntegrator()->usesShaderReorder());
    EXPECT_TRUE(context->getActiveIntegrator()->usesWavefront());

    delegate_->SetRenderSetting(key, VtValue{TfToken{"megakernel"}});
    syncIndex();
    EXPECT_FALSE(context->getActiveIntegrator()->usesShaderReorder());
    EXPECT_FALSE(context->getActiveIntegrator()->usesWavefront());
}

TEST_F(RenderTests, RendersTheNextFrameWithAMaxDepthChangedAfterTheImageWasRendered) {
    scene_->AddPrims({{lightPath, HdPrimTypeTokens->domeLight, makeDomeLight("", true)}});
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 1.0F);

    delegate_->SetRenderSetting(HdFLuxRenderSettingsTokens->maxDepth, VtValue{0});
    executeToConvergence();

    EXPECT_EQ(centerChannel(buffer_, 0), 0.0F);
}

TEST_F(RenderTests, ShowsTheDefaultTextureWhenTheDomeLightLosesItsFile) {
    scene_->AddPrims(
        {{lightPath, HdPrimTypeTokens->domeLight, makeDomeLight("/nonexistent.png", true)}}
    );
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 1), 0.0F);

    scene_->AddPrims({{lightPath, HdPrimTypeTokens->domeLight, makeDomeLight("", true)}});
    scene_->DirtyPrims({{lightPath, HdLightSchema::GetDefaultLocator()}});
    executeToConvergence();

    EXPECT_EQ(centerChannel(buffer_, 1), 1.0F);
}

namespace {
template <typename Value>
HdDataSourceBaseHandle makeTypedParameter(Value const &value, TfToken const &typeName) {
    return HdMaterialNodeParameterSchema::Builder()
        .SetValue(HdRetainedTypedSampledDataSource<Value>::New(value))
        .SetTypeName(HdRetainedTypedSampledDataSource<TfToken>::New(typeName))
        .Build();
}

HdContainerDataSourceHandle makeUniversalUsdPreviewMaterial(
    std::string const &texturePath, TfToken const &sourceColorSpace, GfVec2f const &translation
) {
    static TfToken const primvarName{"primvar"};
    static TfToken const transformName{"transform"};
    static TfToken const textureName{"texture"};
    static TfToken const surfaceName{"surface"};

    HdDataSourceBaseHandle const primvarConnection = makeConnection(primvarName, TfToken{"result"});
    HdDataSourceBaseHandle const transformConnection =
        makeConnection(transformName, TfToken{"result"});
    HdDataSourceBaseHandle const textureConnection = makeConnection(textureName, TfToken{"rgb"});

    std::vector<TfToken> names{primvarName, transformName, textureName, surfaceName};
    std::vector<HdDataSourceBaseHandle> nodes{
        HdMaterialNodeSchema::Builder()
            .SetNodeIdentifier(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken{"UsdPrimvarReader_float2"})
            )
            .SetParameters(
                HdRetainedContainerDataSource::New(
                    TfToken{"varname"}, makeTypedParameter(TfToken{"st"}, TfToken{"token"})
                )
            )
            .Build(),
        HdMaterialNodeSchema::Builder()
            .SetNodeIdentifier(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken{"UsdTransform2d"})
            )
            .SetParameters(
                HdRetainedContainerDataSource::New(
                    TfToken{"translation"}, makeTypedParameter(translation, TfToken{"float2"})
                )
            )
            .SetInputConnections(
                HdRetainedContainerDataSource::New(
                    TfToken{"in"}, HdRetainedSmallVectorDataSource::New(1, &primvarConnection)
                )
            )
            .Build(),
        HdMaterialNodeSchema::Builder()
            .SetNodeIdentifier(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken{"UsdUVTexture"})
            )
            .SetParameters(
                HdRetainedContainerDataSource::New(
                    TfToken{"file"},
                    makeTypedParameter(SdfAssetPath{texturePath, texturePath}, TfToken{"asset"}),
                    TfToken{"wrapS"}, makeTypedParameter(TfToken{"repeat"}, TfToken{"token"}),
                    TfToken{"wrapT"}, makeTypedParameter(TfToken{"repeat"}, TfToken{"token"}),
                    TfToken{"scale"},
                    makeTypedParameter(GfVec4f{1.0F, 1.0F, 1.0F, 1.0F}, TfToken{"float4"}),
                    TfToken{"sourceColorSpace"},
                    makeTypedParameter(sourceColorSpace, TfToken{"token"})
                )
            )
            .SetInputConnections(
                HdRetainedContainerDataSource::New(
                    TfToken{"st"}, HdRetainedSmallVectorDataSource::New(1, &transformConnection)
                )
            )
            .Build(),
        HdMaterialNodeSchema::Builder()
            .SetNodeIdentifier(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken{"UsdPreviewSurface"})
            )
            .SetParameters(
                HdRetainedContainerDataSource::New(
                    TfToken{"diffuseColor"},
                    makeTypedParameter(GfVec3f{0.0F, 0.0F, 0.0F}, TfToken{"color3f"})
                )
            )
            .SetInputConnections(
                HdRetainedContainerDataSource::New(
                    TfToken{"emissiveColor"},
                    HdRetainedSmallVectorDataSource::New(1, &textureConnection)
                )
            )
            .Build(),
    };

    return HdRetainedContainerDataSource::New(
        HdMaterialSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            HdMaterialSchemaTokens->universalRenderContext,
            HdMaterialNetworkSchema::Builder()
                .SetNodes(
                    HdRetainedContainerDataSource::New(names.size(), names.data(), nodes.data())
                )
                .SetTerminals(
                    HdRetainedContainerDataSource::New(
                        HdMaterialTerminalTokens->surface,
                        makeConnection(surfaceName, TfToken{"surface"})
                    )
                )
                .Build()
        )
    );
}

HdContainerDataSourceHandle withVertexTexCoords(
    HdContainerDataSourceHandle const &prim,
    HdTypedSampledDataSource<VtVec2fArray>::Handle const &texCoords
) {
    return HdOverlayContainerDataSource::New(
        HdRetainedContainerDataSource::New(
            HdPrimvarsSchema::GetSchemaToken(),
            HdRetainedContainerDataSource::New(
                TfToken{"st"},
                HdPrimvarSchema::Builder()
                    .SetPrimvarValue(texCoords)
                    .SetInterpolation(
                        HdPrimvarSchema::BuildInterpolationDataSource(HdPrimvarSchemaTokens->vertex)
                    )
                    .SetRole(
                        HdPrimvarSchema::BuildRoleDataSource(
                            HdPrimvarSchemaTokens->textureCoordinate
                        )
                    )
                    .Build()
            )
        ),
        prim
    );
}
} // namespace

TEST_F(RenderTests, FollowsEditsThatBreakAMeshAndFixIt) {
    auto *const normal = bindNormal();
    auto const points = std::make_shared<Editable<VtVec3fArray>>(makeQuad(0.0F));
    auto const tooFewNormals = HdRetainedTypedSampledDataSource<VtVec3fArray>::New(
        VtVec3fArray(3, GfVec3f{0.0F, 0.6F, 0.8F})
    );
    scene_->AddPrims(
        {{meshPath, HdPrimTypeTokens->mesh,
          withFaceVaryingNormals(makeMesh(points), tooFewNormals)}}
    );
    executeToConvergence();
    EXPECT_NEAR(centerNormal(normal)[2], 1.0F, 1e-4F);

    auto tooFewPoints = makeQuad(1.5F);
    tooFewPoints.pop_back();
    points->set(tooFewPoints);
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetPointsLocator()}});
    executeToConvergence();
    EXPECT_EQ(centerNormal(normal), GfVec3f{0.0F});
    EXPECT_EQ(vectorAt(normal, 48), GfVec3f{0.0F});

    points->set(makeQuad(1.5F));
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetPointsLocator()}});
    executeToConvergence();
    EXPECT_EQ(centerNormal(normal), GfVec3f{0.0F});
    EXPECT_NEAR(vectorAt(normal, 48)[2], 1.0F, 1e-4F);
}

TEST_F(RenderTests, RendersAUniversalUsdPreviewSurfaceWithATransformedTextureAndColorSpace) {
    // 4x1 UNorm8 image: left half (128/255, 0, 0), right half (0, 1, 0).
    auto const imagePath = std::filesystem::path{HDFLUX_TEST_OUTPUT_DIR} / "usd-preview-4x1.tif";
    constexpr auto mid = 128.0F / 255.0F;
    auto const pixels =
        std::array{mid, 0.0F, 0.0F, mid, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F};
    flux::test::writeFloatImage(imagePath, pixels, {4, 1}, {}, flux::ImageComponentType::UNorm8);

    auto const texCoords = std::make_shared<Editable<VtVec2fArray>>(VtVec2fArray{
        GfVec2f{0.0F, 0.0F},
        GfVec2f{1.0F, 0.0F},
        GfVec2f{1.0F, 1.0F},
        GfVec2f{0.0F, 1.0F},
    });

    // Center UV is (0.5, 0.5). Translating by (-0.25, 0) samples the left half (u = 0.25).
    // With sourceColorSpace = "raw", 128/255 stays linear rather than sRGB-decoded.
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material,
          makeUniversalUsdPreviewMaterial(
              imagePath.string(), TfToken{"raw"}, GfVec2f{-0.25F, 0.0F}
          )},
         {meshPath, HdPrimTypeTokens->mesh,
          bindMaterial(withVertexTexCoords(makeMesh(makeQuad(0.0F)), texCoords))}}
    );
    executeToConvergence();
    EXPECT_NEAR(centerChannel(buffer_, 0), mid, 1.0e-3F);
    EXPECT_EQ(centerChannel(buffer_, 1), 0.0F);

    // Switching sourceColorSpace to "sRGB" decodes 128/255 to ~0.21586.
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material,
          makeUniversalUsdPreviewMaterial(
              imagePath.string(), TfToken{"sRGB"}, GfVec2f{-0.25F, 0.0F}
          )}}
    );
    scene_->DirtyPrims({{materialPath, HdMaterialSchema::GetDefaultLocator()}});
    executeToConvergence();
    EXPECT_NEAR(centerChannel(buffer_, 0), 0.21586F, 1.0e-3F);
    EXPECT_EQ(centerChannel(buffer_, 1), 0.0F);

    // Translating by (+0.25, 0) samples the right half (u = 0.75, green = 1.0).
    scene_->AddPrims(
        {{materialPath, HdPrimTypeTokens->material,
          makeUniversalUsdPreviewMaterial(
              imagePath.string(), TfToken{"raw"}, GfVec2f{0.25F, 0.0F}
          )}}
    );
    scene_->DirtyPrims({{materialPath, HdMaterialSchema::GetDefaultLocator()}});
    executeToConvergence();
    EXPECT_EQ(centerChannel(buffer_, 0), 0.0F);
    EXPECT_EQ(centerChannel(buffer_, 1), 1.0F);

    // Every corner at u = 0 samples the left half (u = 0.25).
    texCoords->set(VtVec2fArray(4, GfVec2f{0.0F, 0.5F}));
    scene_->DirtyPrims({{meshPath, HdPrimvarsSchema::GetDefaultLocator().Append(TfToken{"st"})}});
    executeToConvergence();
    EXPECT_NEAR(centerChannel(buffer_, 0), mid, 1.0e-3F);
    EXPECT_EQ(centerChannel(buffer_, 1), 0.0F);
}

namespace {
/// It travels along -Z.
HdContainerDataSourceHandle
makeDistantLight(float angle, float intensity, bool visible, bool normalize = false) {
    return HdRetainedContainerDataSource::New(
        HdLightSchema::GetSchemaToken(),
        HdRetainedContainerDataSource::New(
            HdLightTokens->angle, HdRetainedTypedSampledDataSource<float>::New(angle),
            HdLightTokens->intensity, HdRetainedTypedSampledDataSource<float>::New(intensity),
            HdLightTokens->normalize, HdRetainedTypedSampledDataSource<bool>::New(normalize)
        ),
        HdVisibilitySchema::GetSchemaToken(),
        HdVisibilitySchema::Builder()
            .SetVisibility(HdRetainedTypedSampledDataSource<bool>::New(visible))
            .Build()
    );
}
} // namespace

TEST_F(RenderTests, LightsAQuadWithADistantLightWhileItIsVisible) {
    constexpr float intensity{1000.0F};
    auto const setVisible = [&](bool visible) {
        scene_->AddPrims(
            {{lightPath, HdPrimTypeTokens->distantLight,
              makeDistantLight(2.0F, intensity, visible)}}
        );
        scene_->DirtyPrims({{lightPath, HdVisibilitySchema::GetDefaultLocator()}});
        executeToConvergence();
    };
    scene_->AddPrims({{meshPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(0.0F))}});

    // The half angle theta is 1 degree. The irradiance is intensity * 2 pi (1 - cos theta), and the
    // cosine at the quad averages (1 + cos theta) / 2 over the cone. The diffuse BSDF is
    // albedo / pi, so the radiance is albedo * intensity * sin^2 theta. Each sample is within 1e-4
    // of it.
    auto const sinTheta = std::sin(std::numbers::pi_v<float> / 180.0F);
    auto const radiance = fallbackAlbedo * intensity * sinTheta * sinTheta;

    setVisible(true);
    EXPECT_NEAR(centerChannel(buffer_, 0), radiance, 1e-4F * radiance);

    setVisible(false);
    EXPECT_EQ(centerChannel(buffer_, 0), 0.0F);

    setVisible(true);
    EXPECT_NEAR(centerChannel(buffer_, 0), radiance, 1e-4F * radiance);

    scene_->AddPrims(
        {{lightPath, HdPrimTypeTokens->distantLight, makeDistantLight(2.0F, intensity, true, true)}}
    );
    scene_->DirtyPrims({{lightPath, HdLightSchema::GetDefaultLocator()}});
    executeToConvergence();

    // With normalize, the irradiance is intensity / cos^2(theta / 2), so the radiance is
    // albedo * intensity / pi.
    auto const normalized = fallbackAlbedo * intensity / std::numbers::pi_v<float>;
    EXPECT_NEAR(centerChannel(buffer_, 0), normalized, 1e-4F * normalized);
}

namespace {
HdContainerDataSourceHandle withRenderVisibility(
    HdContainerDataSourceHandle const &prim,
    HdTypedSampledDataSource<std::string>::Handle const &rayVisibility,
    HdTypedSampledDataSource<bool>::Handle const &visible
) {
    return HdOverlayContainerDataSource::New(
        HdRetainedContainerDataSource::New(
            HdVisibilitySchema::GetSchemaToken(),
            HdVisibilitySchema::Builder().SetVisibility(visible).Build(),
            HdPrimvarsSchema::GetSchemaToken(),
            HdRetainedContainerDataSource::New(
                TfToken{"karma:object:rendervisibility"},
                HdPrimvarSchema::Builder()
                    .SetPrimvarValue(rayVisibility)
                    .SetInterpolation(
                        HdPrimvarSchema::BuildInterpolationDataSource(
                            HdPrimvarSchemaTokens->constant
                        )
                    )
                    .Build()
            )
        ),
        prim
    );
}
} // namespace

TEST_F(RenderTests, FollowsEditsOfTheRayVisibilityPrimvarOfAMesh) {
    SdfPath const receiverPath{"/receiver"};
    auto const rayVisibility = std::make_shared<Editable<std::string>>("*");
    auto const visible = std::make_shared<Editable<bool>>(true);
    auto points = makeQuad(0.0F);
    for (auto &point : points)
        point[2] = 2.0F;

    // The mesh at z = 2 shadows the receiver at z = 0 from a light that travels along -Z.
    scene_->AddPrims(
        {{meshPath, HdPrimTypeTokens->mesh,
          withRenderVisibility(makeMesh(points), rayVisibility, visible)},
         {receiverPath, HdPrimTypeTokens->mesh, makeMesh(makeQuad(0.0F))},
         {lightPath, HdPrimTypeTokens->distantLight, makeDistantLight(0.0F, 1.0F, true)}}
    );

    // The camera at z = 5 looks at the lit mesh, or past it at the receiver. The camera at z = 1
    // sees only the receiver.
    auto const expectSeen = [&](std::string const &value, bool litFromAbove, bool litBetween) {
        SCOPED_TRACE(value);
        rayVisibility->set(value);
        scene_->DirtyPrims(
            {{meshPath, HdPrimvarsSchema::GetDefaultLocator().Append(
                            TfToken{"karma:object:rendervisibility"}
                        )}}
        );

        executeToConvergence();
        EXPECT_EQ(centerChannel(buffer_, 0) > 0.0F, litFromAbove);

        moveCamera(1.0);
        executeToConvergence();
        EXPECT_EQ(centerChannel(buffer_, 0) > 0.0F, litBetween);
        moveCamera(5.0);
    };

    expectSeen("*", true, false);
    expectSeen("-primary", false, false);

    // Hiding the shadow caster lights the receiver. Showing it restores its secondary mask.
    for (bool enabled : {false, true}) {
        visible->set(enabled);
        scene_->DirtyPrims({{meshPath, HdVisibilitySchema::GetDefaultLocator()}});
        executeToConvergence();
        EXPECT_EQ(centerChannel(buffer_, 0) > 0.0F, !enabled);
    }

    expectSeen("primary", true, true);
    expectSeen("unknown", true, false);
}

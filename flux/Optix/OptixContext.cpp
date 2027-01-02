#include "flux/Optix/OptixContext.h"

#include <optix_stubs.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "flux/Core/Logging.h"
#include "flux/Optix/CudaUtils.h"
#include "flux/Optix/DeviceBuffer.h"
#include "flux/Optix/OptixGeometryPool.h"
#include "flux/Optix/OptixGridPool.h"
#include "flux/Optix/OptixIas.h"
#include "flux/Optix/OptixImageTexturePool.h"
#include "flux/Optix/OptixLightSampler.h"
#include "flux/Optix/OptixProgram.h"
#include "flux/Optix/OptixRaygenIR.h"
#include "flux/Optix/OptixRaygenModule.h"
#include "flux/Optix/OptixSbt.h"
#include "flux/Optix/OptixShaderBinding.h"
#include "flux/Optix/OptixShaderPool.h"
#include "flux/Optix/OptixUtils.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/GridAsset.h"
#include "flux/Scene/MajorantGrid.h"
#include "flux/Scene/Medium.h"
#include "flux/Scene/Primitive.h"
#include "flux/Scene/SceneTableData.h"
#include "flux/Scene/TriangleMesh.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"
#include "kira/SmallVector.h"

namespace flux {
namespace {
/// Statistics of what one sync compiled and linked.
struct CompileStats {
    /// The modules of the shaders that the sync compiled.
    std::vector<OptixShaderPool::ModuleStats> shaders;
    std::size_t liveShaderCount{};

    /// The wall time to compile the shaders and build their modules.
    std::chrono::nanoseconds shaderTime{};
    std::chrono::nanoseconds raygenModuleTime{};
    std::optional<std::chrono::nanoseconds> linkTime;

    /// Logs a table of the shaders at Debug, then a summary at Info.
    /// \pre \c linkTime holds a value.
    void log() const;
};

void CompileStats::log() const {
    using Milliseconds = std::chrono::duration<double, std::chrono::milliseconds::period>;
    auto const toMilliseconds = [](std::chrono::nanoseconds time) {
        return std::chrono::duration_cast<Milliseconds>(time).count();
    };

    std::chrono::nanoseconds slangTime{};
    std::chrono::nanoseconds nvrtcTime{};
    std::chrono::nanoseconds moduleTime{};
    std::string table;
    for (auto const &shader : shaders) {
        slangTime += shader.slangTime;
        nvrtcTime += shader.nvrtcTime;
        moduleTime += shader.moduleTime;
        table += fmt::format(
            "\n\t{:<26}  {:>10.1f}  {:>10.1f}  {:>11.1f}  {:>25}  {:>24}", shader.programName,
            toMilliseconds(shader.slangTime), toMilliseconds(shader.nvrtcTime),
            toMilliseconds(shader.moduleTime), shader.bsdfDirectStackSize, shader.edfDirectStackSize
        );
    }
    if (!shaders.empty())
        LogDebug(
            "OptixContext: statistics for each new shader\n\t{:<26}  Slang (ms)  NVRTC (ms)  "
            "module (ms)  BSDF direct stack (bytes)  EDF direct stack (bytes){}",
            "shader", table
        );

    LogInfo(
        "OptixContext: compile statistics\n"
        "\tnew shader(s)              : {:>8}\n"
        "\tlive shader(s)             : {:>8}\n"
        "\twall time (ms)             : {:>8.1f}\n"
        "\tSlang, summed (ms)         : {:>8.1f}\n"
        "\tNVRTC, summed (ms)         : {:>8.1f}\n"
        "\tshader module, summed (ms) : {:>8.1f}\n"
        "\traygen module (ms)         : {:>8.1f}\n"
        "\tlink (ms)                  : {:>8.1f}",
        shaders.size(), liveShaderCount, toMilliseconds(shaderTime + raygenModuleTime + *linkTime),
        toMilliseconds(slangTime), toMilliseconds(nvrtcTime), toMilliseconds(moduleTime),
        toMilliseconds(raygenModuleTime), toMilliseconds(*linkTime)
    );
}
} // namespace

struct OptixContext::pImpl final : private CudaStreamMixin {
public:
    pImpl(
        Context &context, OptixDeviceContext deviceContext, DeletionQueue &deletionQueue,
        cudaMemPool_t memoryPool, std::span<char const> pathRaygenIR
    )
        : CudaStreamMixin(deletionQueue.getStream()), context(context),
          deviceContext(deviceContext), deletionQueue(deletionQueue), memoryPool(memoryPool),
          pathRaygenIR(pathRaygenIR) {}

    ~pImpl() {
        // Work on the stream may still use the texture objects and programs, and they are not
        // deleted through the deletion queue.
        cudaCheck<false>(cudaStreamSynchronize(getStream()));
    }

    /// Brings every stage up to date with the context, in dependency order.
    void sync();

    Context &context;
    OptixDeviceContext deviceContext;
    DeletionQueue &deletionQueue;
    cudaMemPool_t memoryPool;

public:
    // Geometry. Arrays and GASes are memoized by mesh ID. The table is rebuilt on every sync.

    /// Makes the pool hold exactly the live meshes, then places each at its geometry index.
    void syncGeometry();

    OptixGeometryPool geometryPool{deviceContext, deletionQueue, memoryPool};

    std::vector<OptixTraversableHandle> gasHandles;
    DeviceBuffer<Geometry::Impl> geometries{getStream(), memoryPool};

public:
    // Tables. Rebuilt on every sync.

    /// Rebuilds and uploads the primitive, BSDF, and EDF tables.
    void buildTables();

    SceneTableData table;
    DeviceBuffer<Primitive::Impl> primitives{getStream(), memoryPool};
    DeviceBuffer<BSDF::Impl> bsdfs{getStream(), memoryPool};
    DeviceBuffer<EDF::Impl> edfs{getStream(), memoryPool};

public:
    // Textures.
    OptixImageTexturePool imageTexturePool{deletionQueue, memoryPool};

public:
    // Shaders. Modules are memoized by ShaderAsset ID. The rest is rebuilt on every sync.

    /// Makes the pool hold exactly the assets of the live shader BSDFs and shader EDFs, gives the
    /// assets of the BSDFs a slot and those of the EDFs an EDF slot, and uploads the buffers that
    /// the callables read.
    void syncShaders(CompileStats &stats);

    OptixShaderPool shaderPool{deviceContext};

    /// The ID of the asset at each slot.
    std::vector<std::size_t> shaderBSDFSlotIds;

    /// The ID of the asset at each EDF slot.
    std::vector<std::size_t> shaderEDFSlotIds;

    DeviceBuffer<std::uint32_t> shaderWords{getStream(), memoryPool};
    DeviceBuffer<std::uint32_t> shaderTextureIndices{getStream(), memoryPool};
    DeviceBuffer<OptixShaderBinding> shaderBSDFBindings{getStream(), memoryPool};
    DeviceBuffer<OptixShaderBinding> shaderEDFBindings{getStream(), memoryPool};
    unsigned int shaderBSDFSlotBits{};

public:
    // A module matches one specialization. A linked program also matches the shader slots.

    void syncPrograms(CompileStats &stats);

    std::span<char const> pathRaygenIR;
    std::shared_ptr<OptixRaygenModule const> pathModule;
    std::unique_ptr<OptixProgram> pathProgram;
    std::shared_ptr<OptixRaygenModule const> guideModule;
    std::unique_ptr<OptixProgram> guideProgram;

public:
    // IAS. Rebuilt on every sync.

    /// Rebuilds the IAS over the visible primitives.
    void buildIas();

    OptixIas ias{deletionQueue, memoryPool};
    DeviceBuffer<std::uint32_t> instanceIndices{getStream(), memoryPool};

public:
    // Lights.
    OptixLightSampler lightSampler{deletionQueue, memoryPool};

public:
    // World medium.

    struct MajorantGridKey {
        std::size_t assetId{};
        BlackbodyVolume::Impl blackbody{};
        int log2BrickWidth{};

        friend bool operator==(MajorantGridKey const &, MajorantGridKey const &) = default;
    };

    struct MajorantGridEntry {
        MajorantGridKey key;
        DeviceBuffer<float> values;
        MajorantGrid impl;
    };

    void syncMedium();

    /// \brief Returns the majorant grid of \p volume, which \p entry owns.
    ///
    /// It is empty if \p volume is not a grid.
    [[nodiscard]] MajorantGrid syncMajorantGrid(
        std::optional<MajorantGridEntry> &entry, Ref<Volume const> const &volume, int log2BrickWidth
    );

    OptixGridPool gridPool{getStream(), memoryPool};

    /// Each is set iff its volume of the world medium is a grid.
    std::optional<MajorantGridEntry> densityMajorantGridEntry;
    std::optional<MajorantGridEntry> emissionMajorantGridEntry;
    Medium::Impl worldMedium{};
};

OptixContext::OptixContext(
    Context &context, OptixDeviceContext deviceContext, DeletionQueue &deletionQueue,
    cudaMemPool_t memoryPool, std::span<char const> pathRaygenIR
)
    : pImpl_(
          std::make_unique<pImpl>(context, deviceContext, deletionQueue, memoryPool, pathRaygenIR)
      ) {}

OptixContext::~OptixContext() = default;

void OptixContext::sync() { pImpl_->sync(); }

OptixProgram const &OptixContext::getPathProgram() const noexcept { return *pImpl_->pathProgram; }

OptixCallableLaunchParams OptixContext::getCallableLaunchParams() const noexcept {
    return {
        .imageTextures = pImpl_->imageTexturePool.getImpl(),
        .words = pImpl_->shaderWords.data(),
        .textureIndices = pImpl_->shaderTextureIndices.data(),
    };
}

OptixContext::Impl OptixContext::getImpl() const noexcept {
    auto const &spec = pImpl_->pathModule->getSpec();
    return {
        .traversable = pImpl_->ias.getHandle(),
        .instanceIndices = pImpl_->instanceIndices.data(),
        .table =
            {
                .geometries = pImpl_->geometries.data(),
                .primitives = pImpl_->primitives.data(),
                .bsdfs = pImpl_->bsdfs.data(),
                .edfs = pImpl_->edfs.data(),
            },
        .shaderBSDFBindings = pImpl_->shaderBSDFBindings.data(),
        .shaderEDFBindings = pImpl_->shaderEDFBindings.data(),
        .shaderBSDFSlotBits = pImpl_->shaderBSDFSlotBits,
        .lights = pImpl_->lightSampler.getLightTable(),
        .lightSampler = pImpl_->lightSampler.getImpl(spec.lightSamplerType),
        .worldMedium = pImpl_->worldMedium,
    };
}

void OptixContext::pImpl::sync() {
    CompileStats compileStats;
    buildTables();
    syncGeometry();
    syncShaders(compileStats);
    imageTexturePool.sync(context);
    syncPrograms(compileStats);
    buildIas();
    lightSampler.sync(context, imageTexturePool.getImpl(), ias.getSceneRadius());

    syncMedium();

    if (compileStats.linkTime)
        compileStats.log();
}

void OptixContext::pImpl::syncMedium() {
    gridPool.sync(context);

    worldMedium = {};
    auto const medium = context.getWorldMedium();
    if (!medium) {
        densityMajorantGridEntry.reset();
        emissionMajorantGridEntry.reset();
        return;
    }

    auto const getVolumeImpl = [&](Ref<Volume const> const &volume) {
        auto const gridVolume = volume.dynamicCast<GridVolume const>();
        return gridVolume
                   ? gridVolume->makeImpl(gridPool.getGrid(gridVolume->getGridAsset()->getId()))
                   : volume->getImpl();
    };
    auto const &density = medium->getDensity();
    auto const &emission = medium->getEmission();
    auto const densityMajorantGrid =
        syncMajorantGrid(densityMajorantGridEntry, density, medium->computeDensityLog2BrickWidth());
    auto const emissionMajorantGrid =
        syncMajorantGrid(emissionMajorantGridEntry, emission, Medium::emissionLog2BrickWidth);
    worldMedium = medium->makeImpl(
        getVolumeImpl(density), densityMajorantGrid, //
        getVolumeImpl(medium->getAlbedo()),          //
        getVolumeImpl(emission), emissionMajorantGrid
    );
}

MajorantGrid OptixContext::pImpl::syncMajorantGrid(
    std::optional<MajorantGridEntry> &entry, Ref<Volume const> const &volume, int log2BrickWidth
) {
    auto const gridVolume = volume.dynamicCast<GridVolume const>();
    if (!gridVolume) {
        entry.reset();
        return {};
    }

    auto const key = MajorantGridKey{
        .assetId = gridVolume->getGridAsset()->getId(),
        .blackbody = gridVolume->getImpl().blackbody,
        .log2BrickWidth = log2BrickWidth,
    };
    if (entry && entry->key == key)
        return entry->impl;

    entry.reset();
    auto const data = buildMajorantGrid(*gridVolume, key.log2BrickWidth);
    DeviceBuffer<float> values{getStream(), memoryPool};
    values.copyFromHostAndWait(data.values);
    auto const impl = makeMajorantGrid(data, values.data());
    entry = MajorantGridEntry{.key = key, .values = std::move(values), .impl = impl};
    return impl;
}

void OptixContext::pImpl::syncGeometry() {
    auto const meshes = context.getObjects<TriangleMesh>();
    std::unordered_set<std::size_t> liveMeshIds;
    std::vector<OptixGeometryPool::MeshDesc> addedMeshDesc;
    std::vector<std::size_t> removedMeshIds;

    for (auto const &mesh : meshes) {
        auto const id = mesh->getContextId();
        auto const index = context.getIndex<Geometry>(id);
        bool const needsAreaDistribution = table.geomSamplingMask[index];

        liveMeshIds.insert(id);
        if (this->geometryPool.contains(id)) {
            if (this->geometryPool.hasAreaDistribution(id) == needsAreaDistribution)
                continue;
            removedMeshIds.push_back(id);
        }

        addedMeshDesc.push_back({
            .mesh = mesh,
            .withAreaDistribution = needsAreaDistribution,
        });
    }

    for (auto const id : this->geometryPool.getIds())
        if (!liveMeshIds.contains(id))
            removedMeshIds.push_back(id);

    this->geometryPool.remove(removedMeshIds);
    this->geometryPool.add(addedMeshDesc);

    std::vector<Geometry::Impl> hostGeometries(context.getIndexLimit<Geometry>());
    this->gasHandles.assign(hostGeometries.size(), {});

    for (auto const &mesh : meshes) {
        auto const id = mesh->getContextId();
        auto const index = context.getIndex<Geometry>(id);
        hostGeometries[index] = geometryPool.getImpl(id);
        this->gasHandles[index] = geometryPool.getGas(id);
    }

    this->geometries.copyFromHost(hostGeometries, deletionQueue);
}

void OptixContext::pImpl::buildTables() {
    table.build(context);
    primitives.copyFromHost({table.primitives.data(), table.primitives.size()}, deletionQueue);
    bsdfs.copyFromHost({table.bsdfs.data(), table.bsdfs.size()}, deletionQueue);
    edfs.copyFromHost({table.edfs.data(), table.edfs.size()}, deletionQueue);
}

void OptixContext::pImpl::syncShaders(CompileStats &stats) {
    std::map<std::size_t, Ref<ShaderAsset const>> bsdfAssets;
    for (auto const &bsdf : context.getObjects<BSDF>())
        if (bsdf->getType() == BSDFType::Shader) {
            auto const &asset = static_cast<ShaderBSDF const &>(*bsdf).getAsset();
            bsdfAssets.try_emplace(asset->getId(), asset);
        }
    std::map<std::size_t, Ref<ShaderAsset const>> edfAssets;
    for (auto const &edf : context.getObjects<EDF>())
        if (edf->getType() == EDFType::Shader) {
            auto const &asset = static_cast<ShaderEDF const &>(*edf).getAsset();
            edfAssets.try_emplace(asset->getId(), asset);
        }

    // An asset gets a slot among those of the BSDFs, an EDF slot among those of the EDFs, or both.
    std::unordered_map<std::size_t, std::uint32_t> bsdfSlotsById;
    shaderBSDFSlotIds.clear();
    for (auto const &[id, asset] : bsdfAssets) {
        bsdfSlotsById.emplace(id, static_cast<std::uint32_t>(shaderBSDFSlotIds.size()));
        shaderBSDFSlotIds.push_back(id);
    }
    std::unordered_map<std::size_t, std::uint32_t> edfSlotsById;
    shaderEDFSlotIds.clear();
    for (auto const &[id, asset] : edfAssets) {
        edfSlotsById.emplace(id, static_cast<std::uint32_t>(shaderEDFSlotIds.size()));
        shaderEDFSlotIds.push_back(id);
    }

    auto live = bsdfAssets;
    live.insert(edfAssets.begin(), edfAssets.end());
    kira::SmallVector<Ref<ShaderAsset const>> added;
    for (auto const &[id, asset] : live)
        if (!shaderPool.contains(id))
            added.push_back(asset);

    std::vector<std::uint32_t> hostWords;
    std::vector<std::uint32_t> hostTextureIndices;
    auto const appendData = [&](std::uint32_t slot, std::vector<std::uint32_t> const &words,
                                std::vector<Ref<ImageTexture const>> const &textures) {
        OptixShaderBinding binding{
            .slot = slot,
            .wordOffset = static_cast<std::uint32_t>(hostWords.size()),
            .textureOffset = static_cast<std::uint32_t>(hostTextureIndices.size()),
        };
        hostWords.insert(hostWords.end(), words.begin(), words.end());
        for (auto const &texture : textures)
            hostTextureIndices.push_back(context.getIndex<ImageTexture>(texture->getContextId()));
        return binding;
    };

    std::vector<OptixShaderBinding> hostBSDFBindings(context.getIndexLimit<BSDF>());
    for (auto const &bsdf : context.getObjects<BSDF>()) {
        if (bsdf->getType() != BSDFType::Shader)
            continue;

        auto const &shaderBSDF = static_cast<ShaderBSDF const &>(*bsdf);
        hostBSDFBindings[context.getIndex<BSDF>(bsdf->getContextId())] = appendData(
            bsdfSlotsById.at(shaderBSDF.getAsset()->getId()), shaderBSDF.getWords(),
            shaderBSDF.getTextures()
        );
    }

    // The EDF callables follow the BSDF callables in the SBT.
    std::vector<OptixShaderBinding> hostEDFBindings(context.getIndexLimit<EDF>());
    for (auto const &edf : context.getObjects<EDF>()) {
        if (edf->getType() != EDFType::Shader)
            continue;

        auto const &shaderEDF = static_cast<ShaderEDF const &>(*edf);
        hostEDFBindings[context.getIndex<EDF>(edf->getContextId())] = appendData(
            static_cast<std::uint32_t>(shaderBSDFSlotIds.size()) +
                edfSlotsById.at(shaderEDF.getAsset()->getId()),
            shaderEDF.getWords(), shaderEDF.getTextures()
        );
    }

    std::vector<std::size_t> removed;
    for (auto const id : shaderPool.getIds())
        if (!live.contains(id))
            removed.push_back(id);
    shaderPool.remove(removed);
    auto const start = std::chrono::steady_clock::now();
    stats.shaders = shaderPool.add({added.data(), added.size()});
    stats.shaderTime = std::chrono::steady_clock::now() - start;
    stats.liveShaderCount = live.size();

    shaderWords.copyFromHost({hostWords.data(), hostWords.size()}, deletionQueue);
    shaderTextureIndices.copyFromHost(
        {hostTextureIndices.data(), hostTextureIndices.size()}, deletionQueue
    );
    shaderBSDFBindings.copyFromHost(
        {hostBSDFBindings.data(), hostBSDFBindings.size()}, deletionQueue
    );
    shaderEDFBindings.copyFromHost({hostEDFBindings.data(), hostEDFBindings.size()}, deletionQueue);
    shaderBSDFSlotBits =
        shaderBSDFSlotIds.size() > 1
            ? static_cast<unsigned int>(std::bit_width(shaderBSDFSlotIds.size() - 1))
            : 0U;
}

void OptixContext::pImpl::syncPrograms(CompileStats &stats) {
    auto const spec = OptixRaygenModule::makeSpec(context);
    auto const getModules = [&](std::vector<std::size_t> const &ids) {
        std::vector<std::shared_ptr<OptixShaderModule const>> modules;
        modules.reserve(ids.size());
        for (auto const id : ids)
            modules.push_back(shaderPool.getModule(id));
        return modules;
    };
    auto bsdfModules = getModules(shaderBSDFSlotIds);
    auto edfModules = getModules(shaderEDFSlotIds);
    if (pathProgram && pathModule->getSpec() == spec &&
        std::ranges::equal(pathProgram->getBSDFModules(), bsdfModules) &&
        std::ranges::equal(pathProgram->getEDFModules(), edfModules))
        return;

    if (guideProgram)
        deletionQueue.deleteLater(std::shared_ptr<OptixProgram const>(std::move(guideProgram)));
    if (pathProgram)
        deletionQueue.deleteLater(std::shared_ptr<OptixProgram const>(std::move(pathProgram)));
    if (!pathModule || pathModule->getSpec() != spec) {
        guideModule.reset();
        auto const start = std::chrono::steady_clock::now();
        pathModule = std::make_shared<OptixRaygenModule>(deviceContext, pathRaygenIR, spec);
        stats.raygenModuleTime = std::chrono::steady_clock::now() - start;
    }
    auto const start = std::chrono::steady_clock::now();
    pathProgram = std::make_unique<OptixProgram>(
        deviceContext, deletionQueue, memoryPool, pathModule, std::move(bsdfModules),
        std::move(edfModules)
    );
    stats.linkTime = std::chrono::steady_clock::now() - start;
}

OptixProgram const &OptixContext::getGuideProgram() {
    if (pImpl_->guideProgram)
        return *pImpl_->guideProgram;

    auto const start = std::chrono::steady_clock::now();
    if (!pImpl_->guideModule) {
        auto spec = pImpl_->pathModule->getSpec();
        spec.raygen = OptixRaygen::Guide;
        spec.canSuspend = false;
        pImpl_->guideModule = std::make_shared<OptixRaygenModule>(
            pImpl_->deviceContext, getOptixGuideRaygenIR(), spec
        );
    }
    pImpl_->guideProgram = std::make_unique<OptixProgram>(
        pImpl_->deviceContext, pImpl_->deletionQueue, pImpl_->memoryPool, pImpl_->guideModule,
        pImpl_->pathProgram->getBSDFModules(), pImpl_->pathProgram->getEDFModules()
    );
    auto const elapsed = std::chrono::steady_clock::now() - start;
    LogInfo(
        "OptixContext: guide pipeline (ms) {:.1f}",
        std::chrono::duration<double, std::milli>(elapsed).count()
    );
    return *pImpl_->guideProgram;
}

void OptixContext::pImpl::buildIas() {
    // Instance each visible primitive. Its instance ID is its primitive index, and
    // its instance index is its position among the visible primitives.
    std::vector<OptixIas::InstanceDesc> instanceDescs;
    instanceDescs.reserve(table.primitives.size());
    std::vector<std::uint32_t> instanceIndexByPrimitive(table.primitives.size());
    for (std::size_t index = 0; index < table.primitives.size(); ++index) {
        auto const visibility{table.primRayVisibility[index]};
        if (!any(visibility))
            continue;

        auto const &primitive = table.primitives[index];
        instanceIndexByPrimitive[index] = static_cast<std::uint32_t>(instanceDescs.size());
        auto const bsdfType =
            primitive.hasBSDF() ? table.bsdfs[primitive.bsdfIndex].type : BSDFType::Diffuse;

        // Every geometry is a triangle mesh.
        instanceDescs.push_back({
            .primitiveIndex = static_cast<std::uint32_t>(index),
            .gas = gasHandles.at(primitive.geometryIndex),
            .sbtOffset = OptixSbt::getInstanceOffset(bsdfType, GeometryType::TriangleMesh),
            .transform = table.primTransforms[index],
            .visibility = visibility,
        });
    }

    ias.build(deviceContext, instanceDescs);

    instanceIndices.copyFromHost(
        {instanceIndexByPrimitive.data(), instanceIndexByPrimitive.size()}, deletionQueue
    );
}
} // namespace flux

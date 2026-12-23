#include "flux/Scene/Primitive.h"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "flux/Core/MathUtils.h"
#include "flux/Scene/Context.h"
#include "flux/Scene/Geometry.h"
#include "flux/Scene/TXContext.h"
#include "flux/Shading/BSDF.h"
#include "flux/Shading/EDF.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
/// \brief Returns the object that \p idKey names by its context ID, or creates the one in the
/// inline table \p key.
template <typename T>
[[nodiscard]] Ref<T const> readBinding(
    TXContext &tx, kira::Properties const &props, std::string_view key, std::string_view idKey
) {
    if (props.contains(idKey))
        return tx.get<T>(static_cast<std::size_t>(props.use<std::int64_t>(idKey)));
    if (!props.contains(key))
        return {};
    if (!props.is_type_of<kira::Properties>(key))
        throw kira::Anyhow("Primitive: {} must be an inline table", key);
    return tx.create<T>(props.use_view(key));
}

[[nodiscard]] Vec3f getScale(std::array<float, 12> const &transform) noexcept {
    auto const length = [&](std::size_t column) {
        return std::sqrt(
            transform[column] * transform[column] + transform[column + 4] * transform[column + 4] +
            transform[column + 8] * transform[column + 8]
        );
    };
    return {length(0), length(1), length(2)};
}

[[nodiscard]] bool isSimilarity(std::array<float, 12> const &transform) noexcept {
    constexpr auto tolerance = 1.0e-4F;
    auto const column = [&](std::size_t index) {
        return Vec3f{transform[index], transform[index + 4], transform[index + 8]};
    };
    auto const columns = std::array{column(0), column(1), column(2)};
    auto const squaredScale = (columns[0].norm2() + columns[1].norm2() + columns[2].norm2()) / 3.0F;
    for (std::size_t entry = 0; entry < 9; ++entry) {
        auto const row = entry / 3;
        auto const col = entry % 3;
        auto const expected = row == col ? squaredScale : 0.0F;
        if (!(std::abs(columns[row].dot(columns[col]) - expected) <= tolerance * squaredScale))
            return false;
    }
    return true;
}
} // namespace

Primitive::Primitive(TXContext &tx, kira::Properties const &props) : RenderObject(tx) {
    if (props.contains("transform")) {
        auto const values = props.use_array_view("transform");
        if (values.size() != transform_.size())
            throw kira::Anyhow("Primitive: transform requires 12 row-major matrix elements");
        for (std::size_t index = 0; index < transform_.size(); ++index)
            transform_[index] = values.get<float>(index);
    }

    if (props.contains("geometry_ctx_id")) {
        auto const contextId = static_cast<std::size_t>(props.use<std::int64_t>("geometry_ctx_id"));
        geometry_ = tx.get<Geometry>(contextId);
    } else {
        geometry_ = tx.create<Geometry>(props);
    }

    bsdf_ = readBinding<BSDF>(tx, props, "bsdf", "bsdf_ctx_id");
    edf_ = readBinding<EDF>(tx, props, "edf", "edf_ctx_id");
}

Primitive::Primitive(TXContext &tx, Ref<Geometry const> geometry)
    : RenderObject(tx), geometry_(std::move(geometry)) {
    if (!geometry_)
        throw std::invalid_argument("Primitive: geometry must not be null");
}

Primitive::~Primitive() = default;

Ref<Geometry const> Primitive::getGeometry() const noexcept { return geometry_; }

void Primitive::setGeometry(Ref<Geometry const> geometry) {
    if (!geometry)
        throw std::invalid_argument("Primitive: geometry must not be null");
    if (!getContext() || geometry->getContext() != getContext())
        throw std::invalid_argument("Primitive: geometry belongs to another context");
    setIfDifferent(geometry_, geometry, DirtyBits::Geometry);
}

Ref<BSDF const> Primitive::getBSDF() const noexcept { return bsdf_; }

void Primitive::setBSDF(Ref<BSDF const> bsdf) {
    if (bsdf && (!getContext() || bsdf->getContext() != getContext()))
        throw std::invalid_argument("Primitive: BSDF belongs to another context");
    setIfDifferent(bsdf_, bsdf, DirtyBits::BSDF);
}

Ref<EDF const> Primitive::getEDF() const noexcept { return edf_; }

void Primitive::setEDF(Ref<EDF const> edf) {
    if (edf && (!getContext() || edf->getContext() != getContext()))
        throw std::invalid_argument("Primitive: EDF belongs to another context");
    setIfDifferent(edf_, edf, DirtyBits::EDF);
}

bool Primitive::isLight() const noexcept {
    return visible_ && edf_ && edf_->estimateLuminance() > 0.0F;
}

Primitive::Impl Primitive::getImpl() const {
    if (!visible_)
        return {};

    auto const &context = *getContext();
    return {
        .geometryIndex = context.getIndex<Geometry>(geometry_->getContextId()),
        .bsdfIndex = bsdf_ ? context.getIndex<BSDF>(bsdf_->getContextId()) : Impl::invalidBSDFIndex,
        .edfIndex = isLight() ? context.getIndex<EDF>(edf_->getContextId()) : Impl::invalidEDFIndex,
        .objectId = objectId_,
        .instanceId = instanceId_,
    };
}

Bounds3f Primitive::getWorldBounds() const noexcept {
    auto const bounds = geometry_->getBounds();
    auto worldBounds = Bounds3f{};
    for (std::size_t corner = 0; corner < 8; ++corner) {
        auto const point = Vec3f{
            (corner & 1U) != 0 ? bounds.upper.x() : bounds.lower.x(),
            (corner & 2U) != 0 ? bounds.upper.y() : bounds.lower.y(),
            (corner & 4U) != 0 ? bounds.upper.z() : bounds.lower.z(),
        };
        worldBounds.extend(transformPoint(transform_.data(), point));
    }
    return worldBounds;
}

DirectionCone Primitive::getWorldNormalBounds() const noexcept {
    if (!isSimilarity(transform_))
        return {};

    auto const cone = geometry_->getNormalBounds();
    auto const &t = transform_;
    auto const axis = Vec3f{
        t[0] * cone.axis.x() + t[1] * cone.axis.y() + t[2] * cone.axis.z(),
        t[4] * cone.axis.x() + t[5] * cone.axis.y() + t[6] * cone.axis.z(),
        t[8] * cone.axis.x() + t[9] * cone.axis.y() + t[10] * cone.axis.z(),
    };
    return {.axis = axis.normalize(), .cosTheta = cone.cosTheta};
}

float Primitive::getVolumeScale() const noexcept {
    auto const &t = transform_;
    auto const rowX = Vec3f{t[0], t[1], t[2]};
    auto const rowY = Vec3f{t[4], t[5], t[6]};
    auto const rowZ = Vec3f{t[8], t[9], t[10]};
    return std::abs(rowX.dot(cross(rowY, rowZ)));
}

float Primitive::estimateAreaScale() const noexcept {
    auto const scale = getScale(transform_);
    return (scale.x() * scale.y() + scale.x() * scale.z() + scale.y() * scale.z()) / 3.0F;
}

float Primitive::estimatePower() const noexcept {
    if (!edf_)
        return 0.0F;
    auto const numSides = edf_->isTwoSided() ? 2.0F : 1.0F;
    return numSides * std::numbers::pi_v<float> * geometry_->getSurfaceArea() *
           estimateAreaScale() * edf_->estimateLuminance();
}
} // namespace flux

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

#include "kira/Properties.h"
#include "kira/Vecteur.h"

namespace flux {
using Vec2f = kira::Vec2f;
using Vec2u = kira::Vecteur<std::uint32_t, 2, kira::defaultBackend>;
using Vec3f = kira::Vec3f;
using Spectrum = Vec3f;
using Vec3u = kira::Vecteur<std::uint32_t, 3, kira::defaultBackend>;
using Vec4f = kira::Vec4f;
} // namespace flux

namespace kira {
template <typename Scalar, std::size_t Size, vecteur::VecteurBackend Backend>
struct PropertyProcessor<vecteur::Vecteur<Scalar, Size, Backend>> : std::true_type {
    using Vector = vecteur::Vecteur<Scalar, Size, Backend>;

    static constexpr std::string_view name = "kira::Vecteur";

    static toml::array to_toml(Vector const &vector) {
        toml::array array;
        for (std::size_t index = 0; index < vector.size(); ++index)
            array.push_back(vector[index]);
        return array;
    }

    static Vector from_toml(toml::node &node, auto const &) {
        auto const *array = node.as_array();
        if (!array)
            throw Anyhow("Expected an array, but got {}", toml_type_name(node.type()));
        if constexpr (Size != std::dynamic_extent)
            if (array->size() != Size)
                throw Anyhow("Expected {} elements, but got {}", Size, array->size());

        auto result = [&] {
            if constexpr (Size == std::dynamic_extent)
                return Vector(array->size());
            else
                return Vector{};
        }();
        for (std::size_t index = 0; index < array->size(); ++index) {
            auto const component = array->at(index).template value<Scalar>();
            if (!component)
                throw Anyhow(
                    "Expected a vector element, but got {} at [{}]",
                    toml_type_name(array->at(index).type()), index
                );
            result[index] = *component;
        }
        return result;
    }
};
} // namespace kira

namespace flux {
/// \brief Reads a color, or one number for every channel.
/// \throw kira::Anyhow If the property is missing or is neither.
[[nodiscard]] inline Spectrum useSpectrum(kira::Properties const &props, std::string_view name) {
    if (props.is_type_of<float>(name))
        return Spectrum{props.use<float>(name)};
    return props.use<Spectrum>(name);
}
} // namespace flux

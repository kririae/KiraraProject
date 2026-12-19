#pragma once

/// \file flux/Scene/Udim.h
/// \brief Mari UDIM tile numbering constants shared by host and device code.
///
/// Includes only headers that NVRTC compiles: no kira and no standard library header.

namespace flux {
/// \brief First valid Mari UDIM tile number, corresponding to UV tile (0, 0).
inline constexpr unsigned int udimMinTileId{1001U};

/// \brief Last valid four-digit Mari UDIM tile number.
inline constexpr unsigned int udimMaxTileId{9999U};

/// \brief Number of UDIM columns per row (u in [0, 10)).
inline constexpr unsigned int udimColumns{10U};

/// \brief Number of UDIM rows covered by [udimMinTileId, udimMaxTileId] (v in [0, 900)).
inline constexpr unsigned int udimRows{900U};
} // namespace flux

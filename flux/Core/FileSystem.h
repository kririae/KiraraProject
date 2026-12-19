#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "flux/Core/ResolvedPath.h"
#include "flux/Scene/Udim.h"

namespace flux {
/// \brief Token replaced by a four-digit Mari tile number in a UDIM image path.
inline constexpr std::string_view udimToken{"<UDIM>"};

/// \brief Prefix and suffix surrounding a single \c <UDIM> token.
struct UdimPattern {
    std::string_view prefix;
    std::string_view suffix;
};

/// \brief One discovered tile of a UDIM image pattern.
struct UdimTilePath {
    std::uint32_t tileId{};
    ResolvedPath resolvedPath;
};

/// \brief Splits \p text around its unique \c <UDIM> token, or returns \c std::nullopt when
/// \c <UDIM> is absent or appears more than once.
[[nodiscard]] inline std::optional<UdimPattern> splitUdimPattern(std::string_view text) noexcept {
    auto const tokenPos = text.find(udimToken);
    if (tokenPos == std::string_view::npos)
        return std::nullopt;
    auto const after = tokenPos + udimToken.size();
    if (text.find(udimToken, after) != std::string_view::npos)
        return std::nullopt;
    return UdimPattern{.prefix = text.substr(0, tokenPos), .suffix = text.substr(after)};
}

/// \brief Returns whether \p resolvedPath contains the \c <UDIM> token.
[[nodiscard]] inline bool isUdimPath(ResolvedPath const &resolvedPath) noexcept {
    return resolvedPath.getPathString().find(udimToken) != std::string::npos;
}

/// \brief Parses a four-digit ASCII UDIM tile number in [\c udimMinTileId, \c udimMaxTileId].
[[nodiscard]] inline std::optional<std::uint32_t>
parseUdimTileId(std::string_view digits) noexcept {
    if (digits.size() != 4)
        return std::nullopt;
    auto value = std::uint32_t{};
    for (char ch : digits) {
        if (ch < '0' || ch > '9')
            return std::nullopt;
        value = value * 10U + static_cast<std::uint32_t>(ch - '0');
    }
    if (value < udimMinTileId || value > udimMaxTileId)
        return std::nullopt;
    return value;
}

/// \brief A read-only file of fixed size, read at an offset, from several threads at once.
class RandomAccessFile {
public:
    virtual ~RandomAccessFile() = default;

    [[nodiscard]] virtual std::uint64_t getSize() const noexcept = 0;

    /// \brief Reads the bytes at an offset into a buffer, and returns the count read.
    ///
    /// The count is less than the size of the buffer only at the end of the file or on a failure.
    [[nodiscard]] virtual std::size_t
    read(std::span<std::byte> buffer, std::uint64_t offset) const noexcept = 0;
};

/// \brief Opens resolved paths, from several threads at once.
///
/// A memory failure throws.
class FileSystem {
public:
    virtual ~FileSystem() = default;

    /// \brief Opens a resolved path, or returns null if this file system cannot open it.
    [[nodiscard]] virtual std::unique_ptr<RandomAccessFile>
    open(ResolvedPath const &resolvedPath) const = 0;

    /// \brief Returns the extension of a resolved path, without the dot.
    [[nodiscard]] virtual std::string getExtension(ResolvedPath const &resolvedPath) const = 0;

    /// \brief Lists UDIM tiles matching a \c <UDIM> pattern with unique tile IDs in
    /// [\c udimMinTileId, \c udimMaxTileId], or returns empty by default.
    [[nodiscard]] virtual std::vector<UdimTilePath> resolveUdimTiles(ResolvedPath const &) const {
        return {};
    }
};
} // namespace flux

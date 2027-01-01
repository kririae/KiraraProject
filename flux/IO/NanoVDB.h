#pragma once

#include <nanovdb/GridHandle.h>

#include <string>

namespace flux {
class FileSystem;
class ResolvedPath;

/// \brief Reads one named float, Fp8, or Vec3f grid.
/// \throw kira::Anyhow If it cannot be read.
[[nodiscard]] nanovdb::GridHandle<>
readNanoVDB(ResolvedPath const &path, std::string const &gridName, FileSystem const *fileSystem);
} // namespace flux

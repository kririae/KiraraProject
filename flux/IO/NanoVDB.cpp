#include "flux/IO/NanoVDB.h"

#include <nanovdb/io/IO.h>

#include <Eigen/LU>
#include <exception>
#include <fstream>
#include <istream>
#include <memory>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <utility>

#include "flux/Core/FileSystem.h"
#include "flux/Core/ResolvedPath.h"
#include "kira/Anyhow.h"

namespace flux {
namespace {
/// \brief Opens \p path, or returns null if \p fileSystem cannot open it.
std::unique_ptr<std::streambuf> open(ResolvedPath const &path, FileSystem const *fileSystem) {
    if (isRegularFile(path)) {
        auto file{std::make_unique<std::filebuf>()};
        if (!file->open(u8path(path.getPathString()), std::ios::in | std::ios::binary))
            return nullptr;
        return file;
    }

    auto file{fileSystem ? fileSystem->open(path) : nullptr};
    return file ? std::make_unique<RandomAccessFileBuffer>(std::move(file)) : nullptr;
}
} // namespace

nanovdb::GridHandle<> readNanoVDB(
    ResolvedPath const &path, std::string const &gridName, FileSystem const *fileSystem
) try {
    auto const buffer{open(path, fileSystem)};
    if (!buffer)
        throw std::runtime_error("cannot open the file");
    std::istream stream{buffer.get()};
    stream.exceptions(std::ios::failbit | std::ios::badbit);

    auto handle{nanovdb::io::readGrid(stream, gridName, nanovdb::HostBuffer{})};
    if (!handle.grid<float>() && !handle.grid<nanovdb::Fp8>() && !handle.grid<nanovdb::Fp16>() &&
        !handle.grid<nanovdb::Vec3f>())
        throw std::runtime_error("the grid holds neither float, nor Fp8, nor Fp16, nor Vec3f");
    if (Eigen::Map<Eigen::Matrix3f const>{handle.gridData()->mMap.mMatF}.determinant() == 0.0F)
        throw std::runtime_error("the transform of the grid is singular");
    return handle;
} catch (std::exception const &error) {
    throw kira::Anyhow(
        "NanoVDB: cannot read grid '{}' from '{}': {}", gridName, path.getPathString(), error.what()
    );
}
} // namespace flux

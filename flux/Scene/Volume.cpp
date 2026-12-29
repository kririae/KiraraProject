#include "flux/Scene/Volume.h"

#include <string>

#include "flux/Scene/TXContext.h"
#include "kira/Anyhow.h"

namespace flux {
Ref<Volume> Volume::create(TXContext &tx, kira::Properties const &props) {
    auto const type = props.use<std::string>("type");
    if (type == "box")
        return tx.create<BoxVolume>();
    throw kira::Anyhow("Volume: unsupported type '{}'", type);
}

Volume::Impl BoxVolume::getImpl() const noexcept { return BoxVolume::Impl{}; }
} // namespace flux

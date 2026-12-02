#pragma once

#include "strix/env_flags.hpp"

namespace strix::serve {

[[nodiscard]] inline bool controller_fusion_enabled() {
    static const bool enabled = envcfg::flag("STRIX_RESIDUAL_CONTROLLER_FUSED", true, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace strix::serve

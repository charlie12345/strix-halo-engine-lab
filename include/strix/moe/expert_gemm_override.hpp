#pragma once

#include "strix/env_flags.hpp"

#include <cstdint>
#include <string_view>

namespace strix::moe_core::expert_gemm {

enum class Override : std::uint8_t { table, w4a4, incumbent, fused };

inline constexpr std::string_view kFusedIdentity = "grouped-block-scaled-fused@1";
inline constexpr std::string_view kOverrideEnv = "STRIX_MOE_EXPERT_GEMM";

// Read once per process, after the entry point has bound its startup preset.
[[nodiscard]] inline Override override_from_env() {
    static const Override value = static_cast<Override>(
        ::strix::env_choice(kOverrideEnv.data(), 0U, {"table", "w4a4", "incumbent", "fused"}));
    return value;
}

}  // namespace strix::moe_core::expert_gemm

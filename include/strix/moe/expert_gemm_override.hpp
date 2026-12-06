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

// Activation variant of the integer W4A4 body (Body::grouped_iu4a4): h32 = each 128-input block of the activation rows
// is rotated by the engine's Hadamard transform (core/hadamard.hpp) before the per-row K64 group quantiser, and the
// weight image is stored rotated along K, so the product is preserved while outliers spread over the block; plain = the
// same quantiser on the unrotated values with the unrotated image. The variant is fixed at load (it selects the image).
enum class W4a4Activation : std::uint8_t { h32, plain };
inline constexpr std::string_view kW4a4ActivationEnv = "STRIX_MOE_W4A4_ACT";
[[nodiscard]] constexpr W4a4Activation parse_w4a4_activation(std::string_view value, bool& ok) noexcept {
    ok = value.empty() || value == "h32" || value == "plain";
    return value == "plain" ? W4a4Activation::plain : W4a4Activation::h32;
}
[[nodiscard]] inline W4a4Activation w4a4_activation_from_env() {
    static const W4a4Activation value =
        static_cast<W4a4Activation>(::strix::env_choice(kW4a4ActivationEnv.data(), 0U, {"h32", "plain"}));
    return value;
}

}  // namespace strix::moe_core::expert_gemm

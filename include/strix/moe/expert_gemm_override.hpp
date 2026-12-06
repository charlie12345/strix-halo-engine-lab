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

// Activation variant of the integer W4A4 body (Body::grouped_iu4a4): h128 = each 128-input block of the activation rows
// is rotated by the engine's Hadamard transform (core/hadamard.hpp; "h32" is accepted as the same word, the transform's
// wave-32 name) before the per-row K64 group quantiser, and the weight image is stored rotated along K, so the product
// is preserved while outliers spread over the block; plain = the same quantiser on the unrotated values with the
// unrotated image. STRIX_MOE_W4A4_ACT = policy (default: the model's [moe.a4_policy] rotation) | h128 | h32 | plain.
// The variant is fixed at load (it selects the image).
enum class W4a4Activation : std::uint8_t { h128, plain };
inline constexpr std::string_view kW4a4ActivationEnv = "STRIX_MOE_W4A4_ACT";
// given = false: no explicit variant (empty or "policy"), the model's policy decides.
[[nodiscard]] constexpr W4a4Activation parse_w4a4_activation(std::string_view value, bool& ok, bool& given) noexcept {
    given = value == "h128" || value == "h32" || value == "plain";
    ok = given || value.empty() || value == "policy";
    return value == "plain" ? W4a4Activation::plain : W4a4Activation::h128;
}
// Arm of the W4A4 quality plan (STRIX_MOE_W4A4_ARM): p1 (default) = gate / up and down at A4 on every layer the model's
// policy leaves at A4; p2 = gate / up at A4, the down on the incumbent kernel of the layer (its FP16 / A8 class) on
// every layer. A layer whose gate / up the policy keeps at A8 runs its incumbent kernels in both arms.
enum class W4a4Arm : std::uint8_t { p1, p2 };
inline constexpr std::string_view kW4a4ArmEnv = "STRIX_MOE_W4A4_ARM";
[[nodiscard]] constexpr W4a4Arm parse_w4a4_arm(std::string_view value, bool& ok) noexcept {
    ok = value.empty() || value == "p1" || value == "p2";
    return value == "p2" ? W4a4Arm::p2 : W4a4Arm::p1;
}

}  // namespace strix::moe_core::expert_gemm

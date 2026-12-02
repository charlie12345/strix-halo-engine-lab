#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/tensor_projection.hpp"

namespace strix::profile {

inline constexpr std::string_view kTensorW6Identity = "tensor-q6p32-a16@1";

[[nodiscard]] constexpr Lever tensor_w6_lever(std::string_view name, std::string_view env,
    std::span<const LadderRow> bands) {
    const bool qualified = std::ranges::any_of(bands, [&](const auto& band) {
        return band.lever == name && band.tier == Name::turbo && band.value == "1" &&
               band.identity == kTensorW6Identity && !band.incumbent && !band.promotion.empty() &&
               band.speedup > 1.0 + band.noise;
    });
    return {.name = name, .env = env, .option = "", .value = {"", "", "", "1"}, .builtin = "0",
            .kind = Kind::bit_changing, .ready = {false, false, false, qualified},
            .runnable = {false, false, false, true}, .target = "1", .off = "0",
            .source = "Requires TURBO Gate v2 and a same-device workload timing per backend",
            .omit_builtin_fingerprint = true,
            .identity = {{{"0", "v1"}, {"1", kTensorW6Identity}}},
            .omit_builtin_ladder = true};
}

[[nodiscard]] inline bool tensor_w6_selected(const Resolution& tier, std::string_view name) {
    const auto* entry = tier.find(name);
    if (!entry || entry->value == "0" || entry->value == "off") return false;
    if (entry->value != "1" || tier.profile != Name::turbo)
        throw std::invalid_argument(std::string(name) + " requires value 1 under TURBO");
    return true;
}

// The model supplies role names. All consumers use the same tier admission
// and activation conflict policy before allocating any resident image.
template <class Weights>
[[nodiscard]] Weights apply_tensor_w6(Weights weights, const Resolution& tier, std::string_view head,
    std::string_view attention, std::string_view draft) {
    weights.w6_head = tensor_w6_selected(tier, head);
    weights.w6_attention = tensor_w6_selected(tier, attention);
    if (weights.activation8 && (weights.w6_head || weights.w6_attention))
        throw std::invalid_argument("8-bit activation images conflict with W6 target weights");
    constexpr auto w6 = lowprec::TensorWeight::w6_group32;
    if (weights.w6_head) weights.head = w6;
    if (weights.w6_attention) weights.qkvr = weights.wo = w6;
    if (tensor_w6_selected(tier, draft)) weights.drafter = w6;
    return weights;
}

} // namespace strix::profile

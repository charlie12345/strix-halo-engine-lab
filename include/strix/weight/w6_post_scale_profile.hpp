#pragma once

#include "strix/engine_profile.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::weight {

// CUDA W6 (q6p32) scale-after-accumulate (cuda/core/lowprec/row_weight.cuh, W6ScalePolicy). Off is the EXACT
// bf16(scale * code) weight contract; decode / wide / all select the post-scale producer per regime (TilesM = 1 plus
// local split; TilesM = 2 reuse; both). The profile exports STRIX_CUDA_W6_POST_SCALE, which the resident projection reads.
inline constexpr profile::Lever kCudaW6PostScaleLever{
    .name = "cuda.w6-post-scale", .env = "STRIX_CUDA_W6_POST_SCALE", .option = "",
    .value = {"", "all", "", "all"},
    .builtin = "off", .kind = profile::Kind::bit_changing,
    .ready = {false, true, false, true}, .runnable = {},
    .target = "all", .off = "off",
    .source = "awaits gate v2 and tk_runner58 per-kernel / C1-C8 timing receipts for CUDA W6 rows",
    .omit_builtin_fingerprint = true,
    .identity = {{{"off", "cuda.w6.pre-scale-bf16@1"}, {"decode", "cuda.w6.post-scale-k32@2"},
                  {"wide", "cuda.w6.post-scale-k32@2"}, {"all", "cuda.w6.post-scale-k32@2"}}},
    // Additive opt-in: off is the execution before the row existed, so existing ladder receipt keys stay valid.
    .omit_builtin_ladder = true,
};

// The resolved W6 scale policy value. A non-off value is refused outside FAST and TURBO.
[[nodiscard]] inline std::string_view cuda_w6_post_scale(const profile::Resolution& tier) {
    const auto& lever = kCudaW6PostScaleLever;
    const auto* entry = tier.find(lever.name);
    if (!entry || entry->value.empty() || entry->value == lever.builtin || entry->value == lever.off) return lever.off;
    if (entry->value != "decode" && entry->value != "wide" && entry->value != "all")
        throw std::invalid_argument(std::string(lever.env) + " must be off, decode, wide or all");
    if (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo)
        throw std::invalid_argument(std::string(lever.env) + " requires FAST or TURBO");
    return entry->value == "decode" ? "decode" : entry->value == "wide" ? "wide" : "all";
}

}  // namespace strix::weight

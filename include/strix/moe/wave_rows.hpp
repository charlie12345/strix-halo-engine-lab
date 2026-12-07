#pragma once

#include "strix/moe/h32.hpp"

namespace strix::moe_core {

// Native GGML kind masks for the shared wave-rows launcher. H32 is a separate basis and requires a complete triplet.
[[nodiscard]] constexpr bool moe_wave_rows_kinds(std::uint32_t gate_mask, std::uint32_t up_mask,
    std::uint32_t down_mask) noexcept {
    constexpr std::uint32_t gate_up_set = (1U << 12U) | (1U << 13U) | (1U << 8U) | (1U << 20U);
    constexpr std::uint32_t down_set = gate_up_set | (1U << 7U) | (1U << 14U);
    return gate_mask != 0U && gate_mask == up_mask && (gate_mask & gate_up_set) == gate_mask && down_mask != 0U &&
        (down_mask & down_set) == down_mask;
}
[[nodiscard]] constexpr bool moe_wave_rows_triplet(std::uint32_t gate, std::uint32_t up, std::uint32_t down) noexcept {
    if (h32::paired(gate, up, down)) return true;
    return gate < 32U && up < 32U && down < 32U && moe_wave_rows_kinds(1U << gate, 1U << up, 1U << down);
}

} // namespace strix::moe_core

#pragma once

#include <cstdint>

namespace strix::moe_core {
struct SharedRouterGateLayout {
    std::uint64_t gate_offset = 0;
    std::uint64_t bytes = 0;

    // Router coefficients keep the selected storage. The scalar row stays F32.
    static constexpr SharedRouterGateLayout make(
        std::uint64_t hidden, std::uint64_t experts, bool bf16) noexcept {
        if (!hidden || !experts || hidden > UINT32_MAX || experts > UINT32_MAX)
            return {};
        const auto row_bytes = hidden * (bf16 ? 2U : 4U);
        const auto gate_bytes = hidden * sizeof(float);
        if (experts > (UINT64_MAX - gate_bytes - 3U) / row_bytes) return {};
        const auto offset = (row_bytes * experts + 3U) & ~std::uint64_t{3U};
        return {offset, offset + gate_bytes};
    }
};
}

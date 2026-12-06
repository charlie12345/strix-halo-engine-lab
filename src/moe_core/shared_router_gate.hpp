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

// The multi-row (verify window) form of the same extra row. Each row's sigmoid
// goes to the F32 slot after that row's top-k weights; the router kernel's last
// blocks take one row each, and the shared-expert rows epilogue reads the slot
// instead of the scalar gate dot of its activation launch.
struct SharedRouterGateRows {
    // Router forms that stage every row's activations in LDS and have a consumer: the one-row
    // decode and the four-row window (two-row windows keep their own scalar gate; eight rows
    // are not staged).
    static constexpr bool admits_rows(std::uint32_t rows) noexcept {
        return rows == 1U || rows == 4U;
    }
    static constexpr std::uint64_t slot_offset(std::uint32_t top_k) noexcept {
        return std::uint64_t{top_k} * sizeof(float);
    }
    // The buffer plan reserves exactly one float after the weights (logical_rows 1).
    static constexpr bool admits_route_bytes(std::uint64_t route_weight_bytes, std::uint32_t top_k) noexcept {
        return top_k != 0U && route_weight_bytes == slot_offset(top_k) + sizeof(float);
    }
    // First row block b of a grid of g blocks computes; later rows step by g. Returns
    // >= rows when the block computes none.
    static constexpr std::uint32_t block_row(std::uint32_t grid, std::uint32_t block) noexcept {
        return grid - 1U - block;
    }
    // A row's record is consumed only by the shared-expert step right after its
    // router, on the same hidden row and behind the router's stream.
    template <typename Record>
    static constexpr bool consumes(const Record* record, std::uintptr_t hidden, std::uint32_t step,
        const void* stream) noexcept {
        return record && record->gate && record->hidden == hidden && record->route_step + 1U == step &&
            record->stream == stream;
    }
};
}

#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace strix::moe_core {

// Rows of one grouped chunk at most (the workspace budget may fit fewer: ExactGroupedGeometry::fit). Each chunk
// decodes every touched expert's weights once per output strip, so fewer, longer chunks amortise that decode over
// more (row, slot) pairs; rows are independent, so the chunking never changes a value. Measured (k-exactpf t2,
// gfx1151, Qwen4 geometry, 8192 rows, grouped == serial bytes in every arm): 1024 -> 361-375 ms per MoE layer,
// 2048 -> 301-307, 4096 -> 272-275, 8192 -> 260-264. Scratch is 98,336 bytes per Qwen4 row (8192 rows: 806 MB).
inline constexpr std::uint32_t exact_grouped_max_chunk_rows = 8192U;
// (row, slot) pairs of one chunk at most: the grouped activation launch carries one pair per grid row (y), and the
// 8192-row x top-8 chunk (65,536 pairs) is the measured one; a larger top_k fits fewer rows per chunk.
inline constexpr std::uint64_t exact_grouped_max_pairs = 65536U;
inline constexpr std::uint64_t exact_grouped_workspace_alignment = 256U;

// LDS plan of the exact grouped projection's staged strip trait: a block's `outputs` x width FP32 weight strip,
// decoded once per block instead of once per pair tile. Bytes of dynamic LDS, or 0 = keep the per-tile decode
// (strip over the budget, which keeps 4 blocks of 4 waves per 128 KiB WGP).
inline constexpr std::uint64_t exact_grouped_strip_lds_budget = 32768U;
[[nodiscard]] constexpr std::uint64_t exact_grouped_strip_lds_bytes(std::uint64_t width, std::uint64_t outputs) {
    if (!width || !outputs || width > exact_grouped_strip_lds_budget || outputs > exact_grouped_strip_lds_budget) return 0U;
    const auto bytes = width * outputs * 4U;
    return bytes <= exact_grouped_strip_lds_budget ? bytes : 0U;
}
// Waves per block of that projection. A strip over half the budget bounds the blocks a 128 KiB WGP holds (4 at the
// full 32 KiB budget), so such a block carries 8 waves, each its own pair tiles of the block's expert over the shared
// strip: 8 resident waves per SIMD instead of 4 for the same LDS. A smaller or no strip leaves residency to the
// registers and keeps 4. Scheduling only: every dot keeps its leaves and tree.
inline constexpr std::uint32_t exact_grouped_waves_narrow = 4U, exact_grouped_waves_wide = 8U;
[[nodiscard]] constexpr std::uint32_t exact_grouped_block_waves(std::uint64_t strip_bytes) {
    return strip_bytes * 2U > exact_grouped_strip_lds_budget ? exact_grouped_waves_wide : exact_grouped_waves_narrow;
}

// Lane partition of the exact grouped expert scan (one wave of `lanes` lanes): lane l owns the contiguous experts
// [first, last). The ranges tile [0, experts) in lane order, so a lane-sum scan followed by each lane's own prefix walk
// gives the serial walk's offsets (integer sums: any grouping is exact).
struct ExactGroupedScanRange {
    std::uint32_t first = 0, last = 0;
};
[[nodiscard]] constexpr ExactGroupedScanRange exact_grouped_scan_range(std::uint32_t experts, std::uint32_t lane,
    std::uint32_t lanes = 32U) {
    const auto span = lanes ? experts / lanes + (experts % lanes != 0U) : experts;
    const auto first = static_cast<std::uint64_t>(lane) * span < experts ? lane * span : experts;
    return {first, experts - first > span ? first + span : experts};
}

struct ExactGroupedWorkspace {
    std::uint32_t chunk_rows = 0;
    std::uint64_t bytes = 0;
    bool operator==(const ExactGroupedWorkspace&) const = default;
};

struct ExactGroupedGeometry {
    std::uint64_t hidden, intermediate, experts, top_k;

    // Four header words, two expert arrays and E+1 offsets. Each pair holds
    // a list index, FP32 gate/up slots, and FP32 down dots.
    [[nodiscard]] std::uint64_t fixed_bytes() const { return multiply(4U, add(multiply(3U, experts), 5U)); }
    [[nodiscard]] std::uint64_t row_bytes() const {
        return multiply(multiply(4U, top_k), add(add(1U, multiply(2U, intermediate)), hidden));
    }
    [[nodiscard]] std::uint64_t bytes(std::uint32_t rows) const { return add(fixed_bytes(), multiply(rows, row_bytes())); }

    // The scratch is one aligned slice after the other arena allocations.
    // Dense descriptors have no routed pairs. A routed plan with zero fitted
    // rows needs a larger budget or a smaller prefill arena.
    [[nodiscard]] ExactGroupedWorkspace fit(std::uint32_t rows, std::uint64_t available,
        std::uint64_t alignment = exact_grouped_workspace_alignment) const {
        if (!top_k || !rows) return {};
        if (!hidden || !intermediate || top_k > experts || alignment < exact_grouped_workspace_alignment ||
            alignment % exact_grouped_workspace_alignment)
            throw std::invalid_argument("exact grouped MoE workspace geometry or alignment");
        const auto limit = available / alignment * alignment;
        const auto fixed = fixed_bytes();
        if (limit <= fixed) return {};
        const auto fitted = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            std::min<std::uint64_t>(std::min(rows, exact_grouped_max_chunk_rows), exact_grouped_max_pairs / top_k),
            (limit - fixed) / row_bytes()));
        if (!fitted) return {};
        const auto payload = bytes(fitted);
        return {fitted, (payload / alignment + (payload % alignment != 0U)) * alignment};
    }

private:
    [[nodiscard]] static std::uint64_t add(std::uint64_t a, std::uint64_t b) {
        if (b > UINT64_MAX - a) throw std::overflow_error("exact grouped MoE workspace overflow");
        return a + b;
    }
    [[nodiscard]] static std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
        if (b && a > UINT64_MAX / b) throw std::overflow_error("exact grouped MoE workspace overflow");
        return a * b;
    }
};

} // namespace strix::moe_core

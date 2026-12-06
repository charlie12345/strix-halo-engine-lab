#pragma once

// Pass plan of the routed-expert prompt rows on the grouped FP16 WMMA K-quant envelope (host-pure, no device code).
//
// The envelope runs a prompt step's rows in passes. Each pass builds one CSR over its rows x top_k assignments and
// launches the gate/up and down tiles over at most experts + ceil(assignments / tile_rows) tile batches; each tile
// decodes its expert's weight columns once. The tile is 128 rows when assignments >= 96 x experts, else 64 rows
// (wide_tile). With 256 experts and top_k 8, a 2048-row pass stays below that threshold: 64-row tiles, 512 batches per
// 2048 rows, and every pass streams the whole expert weight set again. A 4096-row pass takes the 128-row tile: 512
// batches per 4096 rows, so the tile batches (weight decodes) per row and the weight passes halve; the padded-row
// bound per row stays the same (16 per row on both).
//
// The per-row arithmetic does not depend on the pass: each row's routed sum is its own slots in ascending order (FP32,
// one BF16 rounding), and a WMMA tile's K order does not depend on the row's position in the tile. The pass size is
// meant as a schedule, not a numerics lever; that the 64-row and 128-row tiles give the same bits at this geometry is
// a device check (2048 vs 4096 logits), not assumed.
//
// STRIX_MOE_PROMPT_PASS_ROWS = 2048 | 4096 | 8192 (unset/empty: 4096). 2048 is the previous fixed schedule.

#include <cstdint>

namespace strix::moe_prompt_pass {

inline constexpr unsigned kChoices[] = {2048U, 4096U, 8192U};
inline constexpr unsigned kDefaultChoice = 1U;  // 4096
inline constexpr unsigned kJoinSlack = 15U;     // a remainder under 16 rows joins the previous pass

[[nodiscard]] constexpr unsigned rows_for_choice(unsigned choice) noexcept {
    return choice < sizeof(kChoices) / sizeof(kChoices[0]) ? kChoices[choice] : kChoices[kDefaultChoice];
}

// Rows of the pass that starts with `left` rows still to run.
[[nodiscard]] constexpr unsigned next_pass(unsigned left, unsigned pass_rows) noexcept {
    return left <= pass_rows + kJoinSlack ? left : pass_rows;
}

// Largest pass a prompt of `rows` rows runs (the scratch is sized for it): a joined tail adds up to 15 rows, rounded
// to the 8-row step of the rows contract.
[[nodiscard]] constexpr unsigned reserved_rows(unsigned rows, unsigned pass_rows) noexcept {
    const unsigned padded = (rows + 7U) / 8U * 8U;
    const unsigned cap = pass_rows + kJoinSlack + 1U;
    return padded < cap ? padded : cap;
}

[[nodiscard]] constexpr unsigned pass_count(unsigned rows, unsigned pass_rows) noexcept {
    unsigned n = 0U;
    for (unsigned r0 = 0U; r0 < rows; ++n) r0 += next_pass(rows - r0, pass_rows);
    return n;
}

// The envelope's tile choice: the 128-row tile once a pass averages >= 96 assignments per expert, else 64 rows.
[[nodiscard]] constexpr bool wide_tile(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    return std::uint64_t{rows} * top_k >= 96ULL * experts;
}
[[nodiscard]] constexpr unsigned tile_rows(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    return wide_tile(rows, top_k, experts) ? 128U : 64U;
}

// Keep a short BF16 code tile for tails. A full pass can amortize the large
// tile's weight loads once it averages at least half a tile per expert.
[[nodiscard]] constexpr unsigned code_tile_rows(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    return rows >= 4096U && experts != 0U && std::uint64_t{rows} * top_k >= 64ULL * experts ? 128U : 32U;
}

// At least one worker per output tile. Each worker walks disjoint CSR batches.
[[nodiscard]] constexpr unsigned persistent_batch_workers(unsigned batches, unsigned column_tiles, unsigned processors) noexcept {
    if (!column_tiles || !processors) return batches;
    const auto workers = (std::uint64_t{processors} + column_tiles - 1U) / column_tiles;
    return workers < batches ? static_cast<unsigned>(workers) : batches;
}

// Tile batches the gate/up and down launches cover for one pass (the grid bound, before empty tiles exit).
[[nodiscard]] constexpr std::uint64_t tile_bound(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    const unsigned tile = tile_rows(rows, top_k, experts);
    const std::uint64_t assignments = std::uint64_t{rows} * top_k;
    const std::uint64_t bound = experts + (assignments + tile - 1U) / tile;
    return assignments < bound ? assignments : bound;
}

// Sum of tile_bound over the passes of a prompt.
[[nodiscard]] constexpr std::uint64_t prompt_tile_bound(unsigned rows, unsigned pass_rows, unsigned top_k,
    unsigned experts) noexcept {
    std::uint64_t total = 0U;
    for (unsigned r0 = 0U; r0 < rows;) {
        const unsigned n = next_pass(rows - r0, pass_rows);
        total += tile_bound(n, top_k, experts);
        r0 += n;
    }
    return total;
}

}  // namespace strix::moe_prompt_pass

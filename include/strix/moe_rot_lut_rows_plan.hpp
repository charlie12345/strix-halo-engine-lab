#pragma once
// Launch plan of the grouped rot-lut routed rows (src/moe_core/hip_moe_rot_lut_rows.inc): which row counts a step
// takes, how a touched expert's pairs are walked, and the grids and device scratch of a step. Host side, any backend;
// the HIP launcher binds these values and its kernels walk exactly the passes described here.
//
// Row count. The kernels have no row limit of their own. A step of R rows holds R x top_k (row, slot) pairs, grouped
// by touched expert. A wave walks its matrix row once per pass of at most kPass pairs (one pair per lane), so an
// expert holding more pairs than one pass takes further passes of the same kernel: a wide cohort (more than 32 rows)
// is tiled in 32-pair passes inside the launch, with no second kernel, no extra launch and no LDS. The grids below do
// not depend on the row count beyond the number of touched experts; only the scratch grows, linearly.
// What bounds a step is the union that feeds it: one R2 / R4 / R8 window, or a cohort union of 4 .. 128 rows.
// Home: shared (backend-neutral MoE planning).
#include <cstddef>
#include <cstdint>

namespace strix::moe_rot_lut_rows {

inline constexpr std::uint32_t kPass = 32U;          // pairs of one walk of a matrix row (one per lane)
inline constexpr std::uint32_t kThreads = 256U;      // threads of a block: eight waves
inline constexpr std::uint32_t kWaves = 8U;          // output rows of a gate / up block (one per wave)
inline constexpr std::uint32_t kDownOutputs = 8U;    // down: output rows of one wave (64 outputs per block)
inline constexpr std::uint32_t kTile = 256U;         // columns of one tile (weight::rot_lut::kTile)
inline constexpr std::uint32_t kCohortMaxRows = 128U;  // kCohortOperatorMaxRows

// Why a step of `rows` rows keeps the incumbent union (null: the grouped rot-lut step takes it).
[[nodiscard]] constexpr const char* row_count_refusal(std::size_t rows, bool cohort) noexcept {
    if (cohort) return rows < 4U || rows > kCohortMaxRows ? "phase=cohort a union outside 4 .. 128 rows" : nullptr;
    return rows != 2U && rows != 4U && rows != 8U ? "phase=window a window outside R2 / R4 / R8" : nullptr;
}

// Passes of a touched expert that holds `pairs` pairs.
[[nodiscard]] constexpr std::uint32_t passes(std::uint32_t pairs) noexcept { return pairs / kPass + (pairs % kPass != 0U ? 1U : 0U); }
// Pass `index` of that expert: the offset of its first pair in the expert's list and its pair count (lane j owns pair
// first + j and stores it; a lane from `count` on stores nothing). count == 0: no such pass.
struct Pass {
    std::uint32_t first = 0, count = 0;
};
[[nodiscard]] constexpr Pass pass(std::uint32_t pairs, std::uint32_t index) noexcept {
    if (index >= passes(pairs)) return {};
    const std::uint32_t first = index * kPass, left = pairs - first;
    return {first, left < kPass ? left : kPass};
}
// Matrix-row walks of one wave for an expert (each pass reads the wave's rows once), against one walk per pair of
// the plain step.
[[nodiscard]] constexpr std::uint32_t row_walks(std::uint32_t pairs) noexcept { return passes(pairs); }

struct Grid {
    std::uint32_t x = 0, y = 0;
    [[nodiscard]] constexpr bool operator==(const Grid& o) const noexcept { return x == o.x && y == o.y; }
};
// The launches of one fused step: H hidden width, I intermediate width, E experts, K routed slots of a row, `active`
// rows in the union and `count` rows committed (rows from `active` on commit zero).
struct Step {
    Grid stage_hidden;  // (H / 256, active), 32 threads
    Grid project;       // gate, up and activation: ((I + 7) / 8, touched experts upper bound), 256 threads
    Grid stage_slots;   // (I / 256, active x K), 32 threads
    Grid down;          // ((H + 63) / 64, touched experts upper bound), 256 threads
    Grid commit;        // ((H + 255) / 256, count), 256 threads
    std::size_t pairs = 0;                                 // active x K
    std::size_t code_words = 0, scales = 0, out_floats = 0;  // device scratch: A8 code words, A8 scales, pair down rows
    std::uint32_t launches = 5U;                           // whatever the row and expert counts
};
[[nodiscard]] constexpr std::size_t a8_code_words(std::size_t rows, std::size_t width) noexcept { return rows * (width / 4U); }
[[nodiscard]] constexpr std::size_t a8_scales(std::size_t rows, std::size_t width) noexcept { return rows * (width / kTile); }
[[nodiscard]] constexpr Step fused_step(std::uint32_t H, std::uint32_t I, std::uint32_t E, std::uint32_t K, std::uint32_t active,
                                        std::uint32_t count) noexcept {
    Step s;
    s.pairs = static_cast<std::size_t>(active) * K;
    const std::uint64_t pair_bound = static_cast<std::uint64_t>(active) * K;
    const auto touched_bound = static_cast<std::uint32_t>(pair_bound < E ? pair_bound : E);
    constexpr std::uint32_t block_outputs = kWaves * kDownOutputs;
    s.stage_hidden = {H / kTile, active};
    s.project = {(I + kWaves - 1U) / kWaves, touched_bound};
    s.stage_slots = {I / kTile, active * K};
    s.down = {(H + block_outputs - 1U) / block_outputs, touched_bound};
    s.commit = {(H + kThreads - 1U) / kThreads, count};
    const std::size_t hidden_words = a8_code_words(active, H), slot_words = a8_code_words(s.pairs, I);
    const std::size_t hidden_scales = a8_scales(active, H), slot_scales = a8_scales(s.pairs, I);
    s.code_words = hidden_words > slot_words ? hidden_words : slot_words;
    s.scales = hidden_scales > slot_scales ? hidden_scales : slot_scales;
    s.out_floats = s.pairs * H;
    return s;
}

}  // namespace strix::moe_rot_lut_rows

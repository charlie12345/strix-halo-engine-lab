#pragma once

// Row planning of a deepseek41 BatchForward step: the step's row limit, how a cohort's rows tile into steps, how a
// step's rows tile into the launches of the row-capped kernel sites, and the residency ledger a wide step is admitted
// against. Host only (no device or model file): BatchForward binds it, the tests exercise it alone.
//
// Three row counts:
//   segment_rows    one request's rows in a step (a decode row, a prompt chunk or a verify window): rings, snapshots
//                   and rollback are laid out for it. Never changes with the step width.
//   qualified_rows  the widest step with a device qualification (STRIX_DS41_BATCH_ROWS16=1).
//   physical_rows   the widest step the forward, the rank packets and the control frame carry. A step above
//                   qualified_rows is explicit (STRIX_DS41_BATCH_ROWS) and admitted against the residency budget.
//
// A step of R rows is one pass over the weights and one exchange per join for every row. Inside it, the kernel sites
// with a row cap (the Q8_0 x A8 products, the F8 rows, the router) launch in parts of at most their cap, each part the
// kernel a narrower step uses for those rows; every other site takes R on its launch grid. So a row's arithmetic is
// that of a step holding only its part, which is the arithmetic of the request alone (the verify-window contract).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::deepseek41::batch_rows {

inline constexpr std::uint32_t segment_rows = 8;
inline constexpr std::uint32_t qualified_rows = 16;
inline constexpr std::uint32_t physical_rows = 64;
// Rows of one launch of a capped kernel site (hip_ds41_layer.hpp enqueue_q8_0_a8 / enqueue_f16_rows, the router).
inline constexpr std::uint32_t site_part_rows = 16;
inline constexpr std::uint32_t router_part_rows = 8;
// Sampled rows of one step: their indices travel in a 32-bit mask of the control frame and their logits in one
// exchange sized for qualified_rows rows.
inline constexpr std::uint32_t sampled_mask_rows = 32;
inline constexpr std::uint32_t sampled_rows_per_step = qualified_rows;
static_assert(segment_rows <= qualified_rows && qualified_rows <= physical_rows && physical_rows % segment_rows == 0U);

// ---- the step's row limit ----

// STRIX_DS41_BATCH_ROWS=N (a multiple of segment_rows in [segment_rows, physical_rows]) names the limit; without it
// STRIX_DS41_BATCH_ROWS16=1 is qualified_rows, =0 segment_rows, and anything else the model's default. Both ranks
// resolve the same value (the serve hello carries it).
struct RowLimit {
    std::uint32_t rows = segment_rows;
    const char* source = "default";  // "rows" | "rows16" | "default" | "rows-invalid" (an unusable value was ignored)
    [[nodiscard]] constexpr bool wide() const noexcept { return rows > qualified_rows; }
};

[[nodiscard]] constexpr std::uint32_t parse_rows(std::string_view text) noexcept {
    if (text.empty() || text.size() > 2U) return 0U;
    std::uint32_t n = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') return 0U;
        n = n * 10U + static_cast<std::uint32_t>(c - '0');
    }
    return n >= segment_rows && n <= physical_rows && n % segment_rows == 0U ? n : 0U;
}

[[nodiscard]] constexpr RowLimit resolve_row_limit(const char* rows, const char* rows16, std::uint32_t default_rows) noexcept {
    const char* source = "default";
    if (rows != nullptr && rows[0] != '\0') {
        if (const auto n = parse_rows(rows); n != 0U) return {n, "rows"};
        source = "rows-invalid";
    }
    if (rows16 != nullptr && (rows16[0] == '0' || rows16[0] == '1') && rows16[1] == '\0')
        return {rows16[0] == '0' ? segment_rows : qualified_rows, source[0] == 'd' ? "rows16" : source};
    return {default_rows, source};
}

// ---- a cohort's rows in steps ----

// One request's rows of a round (consecutive positions; at most segment_rows).
struct Segment {
    std::uint32_t slot = 0, rows = 0;
};
struct StepTile {
    std::uint32_t first_segment = 0, segments = 0, rows = 0;
    [[nodiscard]] constexpr bool operator==(const StepTile&) const = default;
};
// The round's segments in steps of at most `limit` rows, in order, a segment never split (its rows share one step).
// The fewest steps a greedy fill gives: with every segment at most segment_rows and limit a multiple of it, a step
// only closes when the next segment does not fit.
[[nodiscard]] inline std::vector<StepTile> tile_steps(std::span<const Segment> segments, std::uint32_t limit) {
    if (limit < segment_rows || limit > physical_rows) throw std::invalid_argument("deepseek41 batch rows: step limit outside [8, 64]");
    std::vector<StepTile> steps;
    StepTile open;
    for (std::uint32_t i = 0; i < segments.size(); ++i) {
        const auto rows = segments[i].rows;
        if (rows == 0U || rows > segment_rows) throw std::invalid_argument("deepseek41 batch rows: a segment has 1..8 rows");
        for (std::uint32_t j = open.first_segment; j < i; ++j)
            if (segments[j].slot == segments[i].slot) {  // a slot holds one run of a step: its next run opens the next step
                steps.push_back(open);
                open = {i, 0U, 0U};
                break;
            }
        if (open.rows + rows > limit) {
            steps.push_back(open);
            open = {i, 0U, 0U};
        }
        ++open.segments;
        open.rows += rows;
    }
    if (open.segments != 0U) steps.push_back(open);
    return steps;
}
// Steps (weight passes, and exchanges per join) a round of `rows` single-row requests takes.
[[nodiscard]] constexpr std::uint32_t steps_for_rows(std::uint32_t rows, std::uint32_t limit) noexcept {
    return limit == 0U ? 0U : (rows + limit - 1U) / limit;
}

// ---- a step's rows in the launches of a capped site ----

struct RowPart {
    std::uint32_t first = 0, rows = 0;
    [[nodiscard]] constexpr bool operator==(const RowPart&) const = default;
};
struct RowParts {
    std::array<RowPart, physical_rows> part{};
    std::uint32_t count = 0;
    [[nodiscard]] constexpr const RowPart* begin() const noexcept { return part.data(); }
    [[nodiscard]] constexpr const RowPart* end() const noexcept { return part.data() + count; }
};
// rows in parts of at most `cap` rows, in order. rows <= cap: one part, the launch a narrower step makes.
[[nodiscard]] constexpr RowParts site_parts(std::uint32_t rows, std::uint32_t cap) {
    if (cap == 0U || rows > physical_rows) throw std::invalid_argument("deepseek41 batch rows: site parts geometry");
    RowParts out;
    for (std::uint32_t first = 0; first < rows; first += cap) out.part[out.count++] = {first, std::min(cap, rows - first)};
    return out;
}

// The sampled rows of a step the forward takes: every index below the wire mask, at most sampled_rows_per_step of them.
[[nodiscard]] constexpr bool sampled_rows_admitted(std::uint64_t sampled_mask, std::uint32_t rows) noexcept {
    if (rows > physical_rows) return false;
    const std::uint64_t all = rows == 64U ? ~std::uint64_t{0} : (std::uint64_t{1} << rows) - 1U;
    if ((sampled_mask & ~all) != 0U || (sampled_mask >> sampled_mask_rows) != 0U) return false;
    std::uint32_t count = 0;
    for (std::uint64_t m = sampled_mask; m != 0U; m &= m - 1U) ++count;
    return count <= sampled_rows_per_step;
}
// Every row of the step as a 32-bit mask (rows past the mask are never sampled).
[[nodiscard]] constexpr std::uint32_t wire_all_rows(std::uint32_t rows) noexcept {
    return rows >= sampled_mask_rows ? ~std::uint32_t{0} : (std::uint32_t{1} << rows) - 1U;
}
[[nodiscard]] constexpr std::uint32_t wire_row_bit(std::uint32_t row) noexcept {
    return row < sampled_mask_rows ? std::uint32_t{1} << row : 0U;
}

// ---- residency ----

// What one rank holds resident, by owner. The forward fills its own entries from BatchForward::footprint; a
// deployment adds the owners beside it (drafter, channels) before admitting a wide step.
struct Residency {
    struct Entry {
        std::string owner;
        std::uint64_t bytes = 0;
    };
    std::vector<Entry> entries;
    void add(std::string owner, std::uint64_t bytes) { entries.push_back({std::move(owner), bytes}); }
    [[nodiscard]] std::uint64_t total() const noexcept {
        std::uint64_t sum = 0;
        for (const auto& e : entries) sum = sum > UINT64_MAX - e.bytes ? UINT64_MAX : sum + e.bytes;  // saturates: never wraps under a budget
        return sum;
    }
};
struct BudgetVerdict {
    bool fits = false;
    std::uint64_t total = 0, budget = 0;
    [[nodiscard]] std::uint64_t headroom() const noexcept { return fits ? budget - total : 0U; }
    [[nodiscard]] std::uint64_t excess() const noexcept { return fits ? 0U : total - budget; }
};
// budget_bytes == 0: no budget declared, nothing is admitted against it (fits).
[[nodiscard]] inline BudgetVerdict check_budget(const Residency& residency, std::uint64_t budget_bytes) noexcept {
    const auto total = residency.total();
    return {budget_bytes == 0U || total <= budget_bytes, total, budget_bytes};
}
[[nodiscard]] inline std::string describe(const Residency& residency, const BudgetVerdict& verdict) {
    const auto mib = [](std::uint64_t bytes) { return std::to_string((bytes + (std::uint64_t{1} << 19U)) >> 20U) + " MiB"; };
    std::string out = "resident " + mib(verdict.total) + (verdict.budget != 0U ? " of budget " + mib(verdict.budget) : std::string(" (no budget)")) + ":";
    for (const auto& e : residency.entries) out += " " + e.owner + " " + mib(e.bytes) + ";";
    return out;
}

// The forward's own entries for a step limit of `rows`: `workspace_at(rows)` is the step arena at that limit (it is
// the only owner that grows with the step width).
struct ForwardBytes {
    std::uint64_t weights = 0, trellis = 0, state_per_slot = 0, pool = 0;
    std::uint32_t slots = 0;
};
template <class WorkspaceAt>
[[nodiscard]] Residency forward_residency(const ForwardBytes& f, std::uint32_t rows, WorkspaceAt&& workspace_at) {
    Residency r;
    r.add("weights", f.weights);
    r.add("trellis", f.trellis);
    r.add("slot-state", f.state_per_slot * f.slots);
    r.add("kv-pool", f.pool);
    r.add("step-arena-" + std::to_string(rows) + "r", workspace_at(rows));
    return r;
}
// The widest step limit <= requested (stepping down by segment_rows, never below qualified_rows) whose residency
// fits the budget with `beside` (the other owners of the rank) added; 0 when not even qualified_rows fits. A
// requested limit <= qualified_rows is returned as is: the budget governs only the wide step.
template <class WorkspaceAt>
[[nodiscard]] std::uint32_t admitted_rows(std::uint32_t requested, const ForwardBytes& f, std::uint64_t beside, std::uint64_t budget_bytes,
                                          WorkspaceAt&& workspace_at) {
    if (requested <= qualified_rows) return requested;
    for (std::uint32_t rows = std::min(requested, physical_rows); rows >= qualified_rows; rows -= segment_rows) {
        auto residency = forward_residency(f, rows, workspace_at);
        residency.add("beside", beside);
        if (check_budget(residency, budget_bytes).fits) return rows;
    }
    return 0U;
}

}  // namespace strix::deepseek41::batch_rows

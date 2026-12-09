// Host tests of the deepseek41 BatchForward row planning (deepseek41_batch_rows.hpp): the step's row limit, a round's
// segments in steps (1..64 rows), a step's rows in the launches of the capped sites, the sampled-row mask of a wide step
// and the residency ledger a wide step is admitted against. No device, no model file.
#include "strix/deepseek41_batch_rows.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace rows = strix::deepseek41::batch_rows;

int failures = 0;
void expect(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
}
#define EXPECT(x) expect((x), #x, __LINE__)
std::uint32_t draw(std::mt19937& rng, std::uint32_t below) { return static_cast<std::uint32_t>(rng() % below); }
template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}
bool same(const char* a, const char* b) { return std::string(a) == b; }

void test_row_limit() {
    // Nothing set: the model's default, whatever it is.
    EXPECT(rows::resolve_row_limit(nullptr, nullptr, 8U).rows == 8U);
    EXPECT(rows::resolve_row_limit(nullptr, nullptr, 16U).rows == 16U);
    EXPECT(same(rows::resolve_row_limit(nullptr, nullptr, 8U).source, "default"));
    EXPECT(rows::resolve_row_limit("", "", 8U).rows == 8U);
    // The incumbent switch keeps its two values and never names a wide step.
    EXPECT(rows::resolve_row_limit(nullptr, "1", 8U).rows == rows::qualified_rows);
    EXPECT(rows::resolve_row_limit(nullptr, "0", 16U).rows == rows::segment_rows);
    EXPECT(same(rows::resolve_row_limit(nullptr, "1", 8U).source, "rows16"));
    EXPECT(rows::resolve_row_limit(nullptr, "2", 8U).rows == 8U);
    EXPECT(rows::resolve_row_limit(nullptr, "11", 8U).rows == 8U);
    EXPECT(!rows::resolve_row_limit(nullptr, "1", 8U).wide());
    // The explicit limit: multiples of the segment up to the physical rows, and it wins.
    for (std::uint32_t n = 1; n <= 99U; ++n) {
        const auto text = std::to_string(n);
        const auto limit = rows::resolve_row_limit(text.c_str(), "1", 8U);
        const bool valid = n % rows::segment_rows == 0U && n <= rows::physical_rows;
        EXPECT(limit.rows == (valid ? n : rows::qualified_rows));
        EXPECT(same(limit.source, valid ? "rows" : "rows-invalid"));
        EXPECT(limit.wide() == (valid && n > rows::qualified_rows));
        EXPECT(rows::parse_rows(text) == (valid ? n : 0U));
    }
    EXPECT(rows::resolve_row_limit("64", "0", 8U).rows == 64U);
    // An unusable value never widens: the default stays, and the source says why.
    for (const char* bad : {"0", "7", "65", "72", "128", "-8", "8x", " 8", "1e2", "064"}) {
        const auto limit = rows::resolve_row_limit(bad, nullptr, 8U);
        EXPECT(limit.rows == 8U);
        EXPECT(same(limit.source, "rows-invalid"));
    }
    static_assert(rows::resolve_row_limit("32", nullptr, 8U).rows == 32U);
    static_assert(rows::resolve_row_limit(nullptr, nullptr, 8U).rows == 8U);
}

// The invariants of a tiling: every segment in exactly one step, in order, no step above the limit, no slot twice in a
// step, and no step that the next segment would still have fitted into.
void check_tiling(const std::vector<rows::Segment>& segments, std::uint32_t limit) {
    const auto steps = rows::tile_steps(segments, limit);
    std::uint32_t next = 0, total = 0;
    for (std::size_t s = 0; s < steps.size(); ++s) {
        const auto& step = steps[s];
        EXPECT(step.first_segment == next);
        EXPECT(step.segments != 0U);
        std::uint32_t sum = 0;
        std::vector<bool> seen(1024U, false);
        for (std::uint32_t i = 0; i < step.segments; ++i) {
            const auto& seg = segments[step.first_segment + i];
            sum += seg.rows;
            EXPECT(!seen[seg.slot]);
            seen[seg.slot] = true;
        }
        EXPECT(sum == step.rows);
        EXPECT(step.rows <= limit);
        next += step.segments;
        total += step.rows;
        if (s + 1U < steps.size()) {  // closed for a reason: the next segment did not fit, or its slot was already here
            const auto& after = segments[next];
            EXPECT(step.rows + after.rows > limit || seen[after.slot]);
        }
    }
    EXPECT(next == segments.size());
    std::uint32_t want = 0;
    for (const auto& seg : segments) want += seg.rows;
    EXPECT(total == want);
}

void test_tiling() {
    // C single-row requests (a decode cohort) at every limit: ceil(C / limit) steps, full but the last.
    for (std::uint32_t limit = rows::segment_rows; limit <= rows::physical_rows; limit += rows::segment_rows)
        for (std::uint32_t c = 1; c <= 64U; ++c) {
            std::vector<rows::Segment> segments;
            for (std::uint32_t i = 0; i < c; ++i) segments.push_back({i, 1U});
            const auto steps = rows::tile_steps(segments, limit);
            EXPECT(steps.size() == rows::steps_for_rows(c, limit));
            for (std::size_t s = 0; s + 1U < steps.size(); ++s) EXPECT(steps[s].rows == limit);
            check_tiling(segments, limit);
        }
    // The micro-passes a wide step removes: 64 rows are 8 steps at 8, 4 at 16, 2 at 32, 1 at 64.
    EXPECT(rows::steps_for_rows(64U, 8U) == 8U);
    EXPECT(rows::steps_for_rows(64U, 16U) == 4U);
    EXPECT(rows::steps_for_rows(64U, 32U) == 2U);
    EXPECT(rows::steps_for_rows(64U, 64U) == 1U);
    EXPECT(rows::steps_for_rows(32U, 16U) == 2U && rows::steps_for_rows(32U, 32U) == 1U);
    EXPECT(rows::steps_for_rows(33U, 32U) == 2U && rows::steps_for_rows(0U, 32U) == 0U && rows::steps_for_rows(5U, 0U) == 0U);
    // Verify windows (segments of 1..8 rows): never split, a step closes only when the next window does not fit.
    std::mt19937 rng(41U);
    for (int trial = 0; trial < 2000; ++trial) {
        const std::uint32_t limit = rows::segment_rows * (1U + draw(rng, 8U));
        const std::uint32_t count = 1U + draw(rng, 64U);
        std::vector<rows::Segment> segments;
        for (std::uint32_t i = 0; i < count; ++i) segments.push_back({i, 1U + draw(rng, rows::segment_rows)});
        check_tiling(segments, limit);
    }
    // Eight full windows fill one 64-row step exactly; a ninth opens the next.
    {
        std::vector<rows::Segment> segments;
        for (std::uint32_t i = 0; i < 9U; ++i) segments.push_back({i, 8U});
        const auto steps = rows::tile_steps(segments, 64U);
        EXPECT(steps.size() == 2U && steps[0] == (rows::StepTile{0U, 8U, 64U}) && steps[1] == (rows::StepTile{8U, 1U, 8U}));
    }
    // A slot holds one run of a step: its second run opens the next step even with room left.
    {
        const std::vector<rows::Segment> segments{{0U, 2U}, {1U, 2U}, {0U, 2U}, {2U, 1U}};
        const auto steps = rows::tile_steps(segments, 64U);
        EXPECT(steps.size() == 2U && steps[0] == (rows::StepTile{0U, 2U, 4U}) && steps[1] == (rows::StepTile{2U, 2U, 3U}));
        check_tiling(segments, 64U);
    }
    EXPECT(rows::tile_steps({}, 16U).empty());
    const std::vector<rows::Segment> wide{{0U, 9U}}, empty{{0U, 0U}}, one{{0U, 1U}};
    EXPECT(throws([&] { (void)rows::tile_steps(wide, 16U); }));
    EXPECT(throws([&] { (void)rows::tile_steps(empty, 16U); }));
    EXPECT(throws([&] { (void)rows::tile_steps(one, 4U); }));
    EXPECT(throws([&] { (void)rows::tile_steps(one, 72U); }));
}

void test_site_parts() {
    for (const std::uint32_t cap : {rows::router_part_rows, rows::site_part_rows})
        for (std::uint32_t r = 0; r <= rows::physical_rows; ++r) {
            const auto parts = rows::site_parts(r, cap);
            EXPECT(parts.count == (r + cap - 1U) / cap);
            std::uint32_t next = 0;
            for (const auto& part : parts) {
                EXPECT(part.first == next && part.rows >= 1U && part.rows <= cap);
                next += part.rows;
            }
            EXPECT(next == r);
            // Every part but the last is full: a row's part is a function of its index alone (row / cap), so the launch
            // that computes it is the same whatever follows it in the step.
            for (std::uint32_t i = 0; i + 1U < parts.count; ++i) EXPECT(parts.part[i].rows == cap);
            // Up to the cap: one part, the launch a narrower step makes (nothing changes at or below 16 rows).
            if (r != 0U && r <= cap) EXPECT(parts.count == 1U && parts.part[0] == (rows::RowPart{0U, r}));
        }
    // A prefix of a wider step has the parts of the narrower step: rows [0, 16) of a 64-row step are the 16-row step.
    const auto p16 = rows::site_parts(16U, rows::site_part_rows), p64 = rows::site_parts(64U, rows::site_part_rows);
    EXPECT(p16.count == 1U && p64.count == 4U && p64.part[0] == p16.part[0]);
    EXPECT(throws([] { (void)rows::site_parts(8U, 0U); }));
    EXPECT(throws([] { (void)rows::site_parts(65U, 16U); }));
    static_assert(rows::site_parts(64U, 16U).count == 4U);
    static_assert(rows::site_parts(40U, 16U).part[2] == rows::RowPart{32U, 8U});
}

void test_sampled_rows() {
    // The wire mask of a step: every row below 32, and at 32 rows and above the whole word.
    for (std::uint32_t r = 0; r < 32U; ++r) {
        EXPECT(rows::wire_row_bit(r) == (std::uint32_t{1} << r));
        EXPECT(rows::wire_all_rows(r) == (std::uint32_t{1} << r) - 1U);
    }
    for (std::uint32_t r = 32; r <= 64U; ++r) {
        EXPECT(rows::wire_row_bit(r) == 0U);
        EXPECT(rows::wire_all_rows(r) == 0xffffffffU);
    }
    // At or below the qualified rows every mask inside the step is admitted (the incumbent contract).
    for (std::uint32_t r = 1; r <= rows::qualified_rows; ++r) {
        EXPECT(rows::sampled_rows_admitted(rows::wire_all_rows(r), r));
        EXPECT(rows::sampled_rows_admitted(0U, r));
        EXPECT(!rows::sampled_rows_admitted(std::uint64_t{1} << r, r));
    }
    // A wide step: at most 16 sampled rows, all below row 32.
    EXPECT(rows::sampled_rows_admitted(0xffffU, 64U));
    EXPECT(rows::sampled_rows_admitted(0xffff0000U, 64U));
    EXPECT(!rows::sampled_rows_admitted(0x1ffffU, 64U));
    EXPECT(!rows::sampled_rows_admitted(std::uint64_t{1} << 32U, 64U));
    EXPECT(!rows::sampled_rows_admitted(std::uint64_t{1} << 63U, 64U));
    EXPECT(!rows::sampled_rows_admitted(std::uint64_t{1} << 40U, 40U));
    EXPECT(!rows::sampled_rows_admitted(1U, 65U));
    EXPECT(rows::sampled_rows_admitted(0U, 64U));
}

constexpr std::uint64_t mib = std::uint64_t{1} << 20U;
constexpr std::uint64_t gib = std::uint64_t{1} << 30U;

void test_residency() {
    rows::Residency r;
    EXPECT(r.total() == 0U);
    r.add("weights", 60U * gib);
    r.add("slot-state", 3U * gib);
    r.add("step-arena", 2U * gib);
    EXPECT(r.total() == 65U * gib);
    // Inside, at and over a budget; no budget declared admits.
    auto v = rows::check_budget(r, 74U * gib);
    EXPECT(v.fits && v.headroom() == 9U * gib && v.excess() == 0U && v.total == 65U * gib && v.budget == 74U * gib);
    v = rows::check_budget(r, 65U * gib);
    EXPECT(v.fits && v.headroom() == 0U);
    v = rows::check_budget(r, 65U * gib - 1U);
    EXPECT(!v.fits && v.excess() == 1U && v.headroom() == 0U);
    EXPECT(rows::check_budget(r, 0U).fits);
    // The ledger saturates: an absurd owner can never wrap under a budget.
    r.add("absurd", UINT64_MAX - gib);
    EXPECT(r.total() == UINT64_MAX);
    EXPECT(!rows::check_budget(r, 74U * gib).fits);
    // The refusal names every owner and both figures.
    rows::Residency small;
    small.add("weights", 10U * mib);
    small.add("beside", 5U * mib);
    const auto text = rows::describe(small, rows::check_budget(small, 12U * mib));
    EXPECT(text.find("resident 15 MiB") != std::string::npos && text.find("budget 12 MiB") != std::string::npos);
    EXPECT(text.find("weights 10 MiB") != std::string::npos && text.find("beside 5 MiB") != std::string::npos);
    EXPECT(rows::describe(small, rows::check_budget(small, 0U)).find("no budget") != std::string::npos);
}

void test_forward_admission() {
    // A forward whose step arena grows by a fixed number of bytes per row: only that owner moves with the limit.
    rows::ForwardBytes f;
    f.weights = 62U * gib;
    f.trellis = 1U * gib;
    f.state_per_slot = 48U * mib;
    f.pool = 2U * gib;
    f.slots = 64U;
    const auto arena = [](std::uint32_t r) { return std::uint64_t{r} * 96U * mib; };
    const auto fixed = f.weights + f.trellis + f.state_per_slot * f.slots + f.pool;
    for (std::uint32_t r = rows::segment_rows; r <= rows::physical_rows; r += rows::segment_rows) {
        const auto ledger = rows::forward_residency(f, r, arena);
        EXPECT(ledger.entries.size() == 5U);
        EXPECT(ledger.total() == fixed + arena(r));
        EXPECT(ledger.entries.back().owner == "step-arena-" + std::to_string(r) + "r");
    }
    const std::uint64_t budget = 74U * gib;
    // The whole 64-row step fits with nothing beside it (68 GiB + 6 GiB arena = 74 GiB: at the budget, not over).
    EXPECT(fixed + arena(64U) == budget);
    EXPECT(rows::admitted_rows(64U, f, 0U, budget, arena) == 64U);
    // One more byte beside it and the widest step no longer fits: the next one down that does.
    EXPECT(rows::admitted_rows(64U, f, 1U, budget, arena) == 56U);
    // Each owner beside the forward costs step width, monotonically, down to the qualified rows and then nothing.
    std::uint32_t last = 64U;
    for (std::uint64_t beside = 0; beside <= 6U * gib; beside += 256U * mib) {
        const auto got = rows::admitted_rows(64U, f, beside, budget, arena);
        EXPECT(got <= last && (got == 0U || (got >= rows::qualified_rows && got % rows::segment_rows == 0U)));
        if (got != 0U) {
            EXPECT(fixed + arena(got) + beside <= budget);
            if (got < 64U) EXPECT(fixed + arena(got + rows::segment_rows) + beside > budget);
        } else {
            EXPECT(fixed + arena(rows::qualified_rows) + beside > budget);
        }
        last = got;
    }
    EXPECT(rows::admitted_rows(64U, f, 5U * gib, budget, arena) == 0U);
    // The budget governs only the wide step: a limit at or below the qualified rows is returned as asked.
    EXPECT(rows::admitted_rows(16U, f, 100U * gib, budget, arena) == 16U);
    EXPECT(rows::admitted_rows(8U, f, 100U * gib, budget, arena) == 8U);
    // No budget declared: the request.
    EXPECT(rows::admitted_rows(48U, f, 100U * gib, 0U, arena) == 48U);
    // A request never widens.
    EXPECT(rows::admitted_rows(32U, f, 0U, budget, arena) == 32U);
}

}  // namespace

int main() {
    test_row_limit();
    test_tiling();
    test_site_parts();
    test_sampled_rows();
    test_residency();
    test_forward_admission();
    if (failures != 0) {
        std::fprintf(stderr, "deepseek41 batch rows tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("deepseek41 batch rows tests: PASS");
    return 0;
}

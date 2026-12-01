#include "strix/serve/cohort_passes.hpp"

#include <array>
#include <cstdio>

namespace {

using strix::serve::CohortPasses;
using strix::serve::plan_cohort_passes;

int failures = 0;

void check(bool ok, const char* what, unsigned lanes, unsigned cap) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s (lanes %u, cap %u)\n", what, lanes, cap);
        ++failures;
    }
}

constexpr bool splits(CohortPasses plan, unsigned count, unsigned first_rows, unsigned last_rows) {
    return plan.count == count && plan.rows(0U) == first_rows && plan.rows(count - 1U) == last_rows;
}

static_assert(plan_cohort_passes(0U, 16U).count == 0U);
static_assert(splits(plan_cohort_passes(1U, 16U), 1U, 1U, 1U));
static_assert(splits(plan_cohort_passes(16U, 16U), 1U, 16U, 16U));
static_assert(splits(plan_cohort_passes(17U, 16U), 2U, 9U, 8U));
static_assert(splits(plan_cohort_passes(24U, 16U), 2U, 12U, 12U));
static_assert(splits(plan_cohort_passes(32U, 16U), 2U, 16U, 16U));
static_assert(splits(plan_cohort_passes(33U, 16U), 3U, 11U, 11U));
static_assert(splits(plan_cohort_passes(34U, 16U), 3U, 12U, 11U));
static_assert(splits(plan_cohort_passes(40U, 0U), 1U, 40U, 40U));   // no cap: one pass
static_assert(splits(plan_cohort_passes(40U, 64U), 1U, 40U, 40U));  // cap above the cohort: one pass
static_assert(splits(plan_cohort_passes(65535U, 16U), 4096U, 16U, 15U));

// Every plan covers the lanes in order with contiguous passes, no pass exceeds the cap, larger passes come first and
// differ by at most one row, the pass count is the minimum ceil(lanes / cap), and with a cap of at least 3 a cohort
// above the cap never has a pass of one row (cap 2 with an odd cohort cannot avoid one at the minimum count).
void coverage() {
    for (unsigned cap = 0U; cap <= 64U; ++cap) {
        for (unsigned lanes = 1U; lanes <= 512U; ++lanes) {
            const auto plan = plan_cohort_passes(lanes, cap);
            const unsigned limit = cap == 0U ? lanes : cap;
            const unsigned minimum = (lanes + limit - 1U) / limit;
            check(plan.count == minimum, "minimum pass count", lanes, cap);
            unsigned next = 0U;
            for (unsigned pass = 0U; pass < plan.count; ++pass) {
                const auto rows = plan.rows(pass);
                check(plan.first(pass) == next, "contiguous in order", lanes, cap);
                check(rows >= 1U && rows <= limit, "pass within the cap", lanes, cap);
                check(pass == 0U || rows <= plan.rows(pass - 1U), "larger passes first", lanes, cap);
                check(rows + 1U >= plan.rows(0U), "passes differ by at most one row", lanes, cap);
                check(lanes <= limit || limit < 3U || rows >= 2U, "no one-row pass above the cap", lanes, cap);
                next += rows;
            }
            check(next == lanes, "all lanes covered once", lanes, cap);
        }
    }
}

void wide_forward() {
    using strix::serve::run_cohort_passes;
    std::vector<unsigned> tokens(512U), snapshot, picks;
    for (unsigned row = 0; row < tokens.size(); ++row) tokens[row] = row;
    unsigned calls = 0;
    run_cohort_passes(tokens, tokens, 512U, snapshot, picks, [&](unsigned first, unsigned rows, auto ids, auto out) {
        ++calls;
        check(first == 0U && rows == 512U, "64 eight-row windows share one forward", rows, 512U);
        for (unsigned r = 0; r < rows; ++r) out[r] = ids[r] + 1U;
    }, [] { throw std::logic_error("unexpected retirement"); });
    check(calls == 1U && tokens.front() == 1U && tokens.back() == 512U && snapshot.empty(),
          "wide pass publishes all picks after the forward", 512U, 512U);
    bool retired = false;
    try {
        run_cohort_passes(tokens, tokens, 512U, snapshot, picks, [](unsigned, unsigned, auto, auto out) {
            out[0] = 0U;
            throw std::runtime_error("device failure");
        }, [&] { retired = true; });
    } catch (const std::runtime_error&) {}
    check(retired && tokens.front() == 1U, "failed wide pass retires before any pick publishes", 512U, 512U);
}

void chunk_coverage() {
    using strix::serve::plan_cohort_chunk_passes;
    // An eight-lane chunk can share its narrower operators. Two such chunks
    // share one wide operator, with the last two lanes in another pass.
    const std::size_t chunks[] = {8, 8, 2};
    const std::size_t passes[] = {2, 1};
    const auto plan = plan_cohort_chunk_passes(chunks, passes, 18);
    check(plan.size() == 2U, "two physical passes", 18, 16);
    if (plan.size() == 2U) {
        check(plan[0].first_member == 0U && plan[0].members == 16U && plan[0].first_chunk == 0U && plan[0].chunks == 2U,
              "two chunks share one forward", 18, 16);
        check(plan[1].first_member == 16U && plan[1].members == 2U && plan[1].first_chunk == 2U && plan[1].chunks == 1U,
              "tail pass starts at the next member", 18, 16);
    }
    const auto one = plan_cohort_chunk_passes(chunks, {}, 18);
    check(one.size() == 1U && one.front().members == 18U && one.front().chunks == 3U,
          "implicit single forward", 18, 0);
    const auto rejects = [](std::span<const std::size_t> sizes, std::span<const std::size_t> caps, std::size_t members) {
        try { static_cast<void>(plan_cohort_chunk_passes(sizes, caps, members)); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(rejects(chunks, std::array<std::size_t, 1>{2}, 18), "missing chunks", 18, 16);
    check(rejects(chunks, std::array<std::size_t, 1>{4}, 18), "extra chunks", 18, 16);
    check(rejects(chunks, std::array<std::size_t, 2>{0, 3}, 18), "empty pass", 18, 16);
    check(rejects(std::array<std::size_t, 2>{18, 0}, {}, 18), "empty chunk", 18, 16);
    check(rejects(chunks, passes, 17), "extra members", 17, 16);
    check(rejects(chunks, passes, 19), "missing members", 19, 16);
}

void active_row_coverage() {
    using strix::serve::CohortRowPrefix;
    using strix::serve::plan_cohort_row_order;
    std::array<CohortRowPrefix, 16> windows{};
    for (std::size_t member = 0; member < windows.size(); ++member)
        windows[member] = {2, 1U + (member % 2U)};
    const auto plan = plan_cohort_row_order(windows);
    check(plan.rows.size() == 32U && plan.active == 24U, "active union excludes eight padded routes", 16, 16);
    std::array<std::array<unsigned, 2>, 16> seen{};
    for (std::size_t i = 0; i < plan.rows.size(); ++i) {
        const auto [member, row] = plan.rows[i];
        ++seen.at(member).at(row);
        check((i < plan.active) == (row < windows[member].active), "active rows before padding", 16, 16);
        if (i != 0U && i != plan.active) {
            const auto prev = plan.rows[i - 1U];
            check(prev.member < member || (prev.member == member && prev.row < row), "keep order within each prefix", 16, 16);
        }
    }
    for (const auto& rows : seen)
        check(rows[0] == 1U && rows[1] == 1U, "every destination included once", 16, 16);
    bool rejected = false;
    try { static_cast<void>(plan_cohort_row_order(std::array{CohortRowPrefix{2, 3}})); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "reject invalid prefix", 16, 16);
}

}  // namespace

int main() {
    coverage();
    wide_forward();
    chunk_coverage();
    active_row_coverage();
    if (failures) {
        std::fprintf(stderr, "cohort passes tests: %d failures\n", failures);
        return 1;
    }
    std::printf("cohort passes tests: PASS\n");
    return 0;
}

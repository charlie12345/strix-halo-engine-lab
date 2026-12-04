// Fixed-K draft rounds: the backend-neutral policy pieces (depth cap, chooser, planner, per-lane admission).
#include "strix/serve/proposal_depth.hpp"
#include "strix/spec/draft/fixed_depth.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

void test_fixed_depth_k() {
    using strix::spec::draft::fixed_depth_k;
    using Caps = strix::spec::draft::FixedDepthCaps;
    expect(fixed_depth_k(0U, Caps{16U, 64U, 100U, 63U}) == 0U, "off drafts nothing extra");
    expect(fixed_depth_k(7U, Caps{16U, 64U, 100U, 63U}) == 7U, "K=7");
    expect(fixed_depth_k(7U, Caps{8U, 64U, 100U, 63U}) == 7U, "an 8-row block holds K=7");
    expect(fixed_depth_k(7U, Caps{6U, 64U, 100U, 63U}) == 5U, "block cap");
    expect(fixed_depth_k(7U, Caps{16U, 4U, 100U, 63U}) == 3U, "verify rows cap");
    expect(fixed_depth_k(7U, Caps{16U, 64U, 3U, 63U}) == 2U, "remaining tokens cap");
    expect(fixed_depth_k(7U, Caps{16U, 64U, 1U, 63U}) == 0U, "last token is a plain step");
    expect(fixed_depth_k(7U, Caps{16U, 64U, 100U, 4U}) == 4U, "chain cap");
    // The process switch is off unless the variable is set.
    if (!std::getenv("STRIX_SPEC_FIXED_DEPTH"))
        expect(strix::spec::draft::fixed_depth() == 0U, "fixed depth defaults off");
}

void test_round_work_fixed() {
    using C = strix::spec::MeasuredRoundDepth::Candidate;
    const strix::spec::RoundWorkHistory history;
    const strix::serve::CycleCost prior;  // 48 ms per pass + 7.5 ms per row
    // Low expected yield: the price keeps the plain round.
    const std::array candidates{C{{1U, 1U, 1U}, 1.05, 1U, 2U}, C{{4U, 1U, 4U}, 1.1, 1U, 5U},
                                C{{7U, 1U, 7U}, 1.1, 1U, 8U}, C{{8U, 1U, 8U}, 1.1, 1U, 9U}};
    const auto priced = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, nullptr, 0U);
    expect(priced.shape.depth == 0U, "priced round stays plain");
    const auto fixed = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, nullptr, 7U);
    expect(fixed.shape.depth == 7U && !fixed.probe && fixed.ms > 0.0, "fixed K=7 takes the 7-row shape");
    const auto three = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, nullptr, 3U);
    expect(three.shape.depth == 1U, "fixed K=3 takes the deepest offered shape within K");
    // Same answer when the regime has measured prices for other depths only.
    const std::array quotes{strix::serve::RoundWorkQuote{.depth = 4U, .verify_rows = 5U, .verify_passes = 1U, .ms = 70.0}};
    const strix::serve::MeasuredRoundWorkBand band{.plain_ms = 55.5, .drafts = quotes};
    const auto measured = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, &band, 7U);
    expect(measured.shape.depth == 0U, "a measured band without a K quote keeps its admission (no prior fallback)");
    const std::array quotes7{strix::serve::RoundWorkQuote{.depth = 7U, .verify_rows = 8U, .verify_passes = 1U, .ms = 63.0}};
    const strix::serve::MeasuredRoundWorkBand band7{.plain_ms = 29.0, .drafts = quotes7};
    const auto quoted = strix::serve::choose_round_work(history, prior, 1U, 1U, candidates, false, 0.0, &band7, 7U);
    expect(quoted.shape.depth == 7U && quoted.ms > 62.0 && quoted.ms < 64.0, "fixed K takes its quoted band price");
}

void test_planner_fixed() {
    const strix::serve::CycleCost prior;
    strix::serve::ProposalDepthPlanner planner;
    const std::vector<strix::serve::ProposalDepthLane> lanes(3U);
    std::array<std::uint32_t, 3> rooms{7U, 7U, 3U};
    planner.plan(rooms, lanes, 12U, 0U, prior, 0.5, 1.0, 7U);
    expect(rooms == std::array<std::uint32_t, 3>{7U, 5U, 0U}, "spare rows bound fixed rooms in rotation order");
    rooms = {7U, 7U, 3U};
    planner.plan(rooms, lanes, 20U, 1U, prior, 0.5, 1.0, 4U);
    expect(rooms == std::array<std::uint32_t, 3>{4U, 4U, 3U}, "K caps every lane, room caps a short lane");
    // Per-lane admission: a lane that keeps most drafts runs K, a lane that rejects keeps its measured prefix.
    const std::array<double, 7> tried{8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0};
    const std::array<double, 7> high{8.0, 7.0, 7.0, 6.0, 6.0, 5.0, 5.0};
    const std::array<double, 7> low{1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<strix::serve::ProposalDepthLane> mixed{{tried, high}, {tried, low}};
    std::array<std::uint32_t, 2> two{7U, 7U};
    planner.plan(two, mixed, 20U, 0U, prior, 0.5, 1.0, 7U, 2.0);
    expect(two[0] == 7U, "admitted lane runs K");
    expect(two[1] == strix::serve::measured_proposal_prefix(mixed[1], 7U, 0.5, 1.0).depth && two[1] < 7U,
           "lane below the admission keeps its trimmed measured prefix");
}

void test_lane_admission() {
    using strix::serve::fixed_lane_prefix;
    using strix::serve::served_proposal_prefix;
    const std::array<double, 7> tried{8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0};
    const std::array<double, 7> high{8.0, 7.0, 7.0, 6.0, 6.0, 5.0, 5.0};
    const std::array<double, 7> low{2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const strix::serve::ProposalDepthLane h{tried, high}, l{tried, low};
    expect(fixed_lane_prefix(h, 7U, 0U, 0.0, 0.5, 1.0).depth == 0U, "switch off admits nothing");
    expect(fixed_lane_prefix(l, 7U, 7U, 0.0, 0.5, 1.0).depth == 7U, "min_accept 0 admits every lane");
    expect(fixed_lane_prefix(h, 5U, 7U, 0.0, 0.5, 1.0).depth == 5U, "room caps K");
    expect(fixed_lane_prefix(h, 0U, 7U, 0.0, 0.5, 1.0).depth == 0U, "no room, no draft");
    const auto hk = fixed_lane_prefix(h, 7U, 7U, 2.0, 0.5, 1.0);
    expect(hk.depth == 7U && hk.accepted > 2.0, "high-acceptance lane admitted at 2 kept tokens");
    expect(fixed_lane_prefix(l, 7U, 7U, 2.0, 0.5, 1.0).depth == 0U, "low-acceptance lane not admitted");
    const auto trimmed = strix::serve::measured_proposal_prefix(l, 7U, 0.5, 1.0);
    const auto served = served_proposal_prefix(l, 7U, 0.5, 1.0, 7U, 2.0);
    expect(served.depth == trimmed.depth && served.accepted == trimmed.accepted, "not admitted = incumbent prefix");
    expect(served_proposal_prefix(h, 7U, 0.5, 1.0, 0U, 0.0).depth ==
           strix::serve::measured_proposal_prefix(h, 7U, 0.5, 1.0).depth, "off = incumbent prefix");
}

void test_candidate_ladder() {
    using strix::serve::next_candidate_depth;
    auto ladder = [](std::uint32_t max_room, bool every, std::uint32_t fixed) {
        std::vector<std::uint32_t> out;
        for (std::uint32_t d = 1U; d <= max_room; d = next_candidate_depth(d, max_room, every, fixed)) {
            out.push_back(d);
            if (d == max_room) break;
        }
        return out;
    };
    expect(ladder(15U, false, 0U) == std::vector<std::uint32_t>{1U, 2U, 4U, 8U, 15U}, "incumbent ladder unchanged");
    expect(ladder(15U, false, 7U) == std::vector<std::uint32_t>{1U, 2U, 4U, 7U, 14U, 15U}, "ladder offers K=7");
    expect(ladder(7U, false, 7U) == std::vector<std::uint32_t>{1U, 2U, 4U, 7U}, "K at the room edge");
    expect(ladder(5U, false, 7U) == std::vector<std::uint32_t>{1U, 2U, 4U, 5U}, "K beyond the room is not offered");
    expect(ladder(4U, true, 3U) == std::vector<std::uint32_t>{1U, 2U, 3U, 4U}, "calibrated ladder offers every depth");
}

}  // namespace

int main() {
    test_fixed_depth_k();
    test_round_work_fixed();
    test_planner_fixed();
    test_lane_admission();
    test_candidate_ladder();
    if (failures != 0) return 1;
    std::puts("spec fixed depth tests PASS");
    return 0;
}

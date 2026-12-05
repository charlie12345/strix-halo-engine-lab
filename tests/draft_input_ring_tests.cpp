// Drafter input ring (strix/spec/draft_input_ring.hpp, STRIX_SPEC_LAGGED_COMMIT). Random windows, keeps, usable
// rows, EOS stops, proposal failures and admit/evict: the ring entry written from the device greedy prefix, the
// device frontier advance and the chained drafts equals, bitwise, the inputs the host derives after reading the
// round (the drafter's observe of the reply followed by finish_resident_inputs' reset of a not fully usable lane, and
// the packing of anchor + chained drafts). A stale entry of an evicted slot never matches a new admission's take,
// and a corrupted entry fails the host reconcile.
#include "strix/spec/draft_input_ring.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <vector>

namespace {

namespace spec = strix::spec;
constexpr unsigned kVocab = 40U;
constexpr unsigned kStride = 6U;  // drafter max_drafts
constexpr unsigned kSlots = 6U;

struct Pick {
    std::uint32_t token;
    unsigned failure;
};

// Host form of serve::DraftWindowPicks.
struct HostWindow {
    const unsigned* picks;
    const unsigned* starts;
    const unsigned* keeps;
    const Pick* drafts;
    unsigned operator()(unsigned row) const { return picks[row]; }
    unsigned window_start(unsigned lane) const { return starts[lane]; }
    unsigned window_keep(unsigned lane) const { return keeps[lane]; }
    unsigned draft(unsigned lane, unsigned i) const {
        if (i >= kStride) return kVocab;
        const auto& pick = drafts[std::size_t{lane} * kStride + i];
        return pick.failure != 0U ? kVocab : pick.token;
    }
};

int failures = 0;
void check(bool ok, const char* what, unsigned round, unsigned lane) {
    if (ok) return;
    if (++failures < 20) std::fprintf(stderr, "FAIL %s round=%u lane=%u\n", what, round, lane);
}

bool same_next(const spec::RoundDraftNext& a, const spec::RoundDraftNext& b) {
    return spec::same_round_draft_next(a, b);
}

}  // namespace

int main() {
    std::mt19937 rng(20261205U);
    const auto uniform = [&](unsigned lo, unsigned hi) { return std::uniform_int_distribution<unsigned>(lo, hi)(rng); };
    std::vector<spec::DraftRingEntry> storage(std::size_t{spec::kDraftRingDepth} * kSlots);
    std::uint32_t head = 0U;
    const spec::DraftRingView ring{storage.data(), &head, kSlots};
    std::vector<std::uint64_t> lease(kSlots, 1U);
    std::vector<bool> admitted(kSlots, true);
    std::vector<std::uint32_t> position(kSlots, 3U);
    std::uint16_t taps[4]{};
    unsigned ready_lanes = 0U, stale_checks = 0U, corrupt_checks = 0U;

    for (unsigned round = 0; round < 4000U; ++round) {
        // Admit / evict: an evicted slot readmits with a new lease (sequence) and position.
        for (unsigned slot = 0; slot < kSlots; ++slot) {
            if (uniform(0U, 9U) != 0U) continue;
            admitted[slot] = !admitted[slot];
            if (admitted[slot]) {
                ++lease[slot];
                position[slot] = uniform(0U, 20U);
            }
        }
        std::vector<unsigned> slots;
        for (unsigned slot = 0; slot < kSlots; ++slot)
            if (admitted[slot]) slots.push_back(slot);
        if (slots.empty()) continue;
        std::shuffle(slots.begin(), slots.end(), rng);

        const auto windows = static_cast<unsigned>(slots.size());
        std::vector<unsigned> starts(windows + 1U, 0U), ids, top, keep(windows), usable(windows);
        std::vector<std::vector<unsigned>> stops(windows);
        std::vector<spec::RoundDraftSeed> seeds(windows);
        for (unsigned w = 0; w < windows; ++w) {
            const unsigned rows = uniform(1U, 7U);
            starts[w + 1U] = starts[w] + rows;
            for (unsigned r = 0; r < rows; ++r) {
                ids.push_back(uniform(0U, kVocab - 1U));
                // Mostly agree with the next draft row so long prefixes occur; sometimes an out-of-vocabulary pick.
                top.push_back(uniform(0U, 30U) == 0U ? kVocab + 3U : uniform(0U, kVocab - 1U));
            }
            for (unsigned r = 0; r + 1U < rows; ++r)
                if (uniform(0U, 3U) != 0U) ids[starts[w] + r + 1U] = top[starts[w] + r];
            if (uniform(0U, 2U) == 0U) stops[w].push_back(uniform(0U, kVocab - 1U));  // EOS
            usable[w] = uniform(0U, 4U) == 0U ? uniform(1U, rows) : rows;
            const auto slot = slots[w];
            const unsigned tap_limit = uniform(0U, 5U) == 0U ? uniform(0U, 8U) : 4096U;
            seeds[w] = {{taps, position[slot], 0U, position[slot], ids[starts[w]]},
                        {lease[slot], position[slot], ids[starts[w]], uniform(1U, kStride + 2U), false},
                        tap_limit, starts[w], rows, w, slot};
        }
        // Padding lane of a wide round (width 0).
        if (uniform(0U, 4U) == 0U) seeds.push_back({{}, {}, 0U, 0U, 0U, 0U, slots.front()});
        const auto lanes = static_cast<unsigned>(seeds.size());

        // Device greedy prefix (core::GreedyPrefixTransform with the resident table and usable rows).
        for (unsigned w = 0; w < windows; ++w) {
            auto row = starts[w] + 1U;
            const auto end = starts[w] + usable[w];
            for (; row < end; ++row) {
                const auto pick = top[row - 1U];
                if (ids[row] != pick) break;
                if (std::ranges::find(stops[w], pick) != stops[w].end()) break;
            }
            keep[w] = row - starts[w];
        }
        // Device frontier advance (serve::AdvanceRoundDrafts with resident usable rows).
        std::vector<spec::RoundDraftNext> next(lanes);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& seed = seeds[lane];
            if (seed.width == 0U) {
                next[lane] = {{}, {}, seed.slot};
                continue;
            }
            const auto accepted = usable[seed.window] != seed.width ? 0U : keep[seed.window];
            const auto id = accepted > 0U && accepted <= seed.width ? top[seed.row + accepted - 1U] : kVocab;
            bool stopped = false;
            for (const auto stop : stops[seed.window]) stopped = stopped || id == stop;
            next[lane] = spec::advance_round_draft(seed, accepted, id, stopped, kVocab);
        }
        // Chained drafts of the next round, with proposal failures.
        std::vector<Pick> drafts(std::size_t{lanes} * kStride);
        for (auto& pick : drafts)
            pick = {uniform(0U, 12U) == 0U ? kVocab + 1U : uniform(0U, kVocab - 1U), uniform(0U, 15U) == 0U ? 1U : 0U};

        const HostWindow window{top.data(), starts.data(), keep.data(), drafts.data()};
        const spec::WriteDraftRing<HostWindow> write{seeds.data(), next.data(), window, ring, kVocab, lanes};
        for (unsigned lane = 0; lane < lanes; ++lane) write(lane);
        spec::AdvanceDraftRingHead{&head}(0U);

        std::vector<std::span<const unsigned>> stop_spans(stops.begin(), stops.end());
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto& seed = seeds[lane];
            if (seed.width == 0U) continue;
            auto& entry = ring.at(seed.slot, head - 1U);
            // Host after reading round N: observe of the reply, then finish_resident_inputs' reset.
            const auto accepted = usable[seed.window] == seed.width ? keep[seed.window] : 0U;
            const auto id = accepted > 0U && accepted <= seed.width ? top[seed.row + accepted - 1U] : kVocab;
            const bool stopped = std::ranges::find(stops[seed.window], id) != stops[seed.window].end();
            auto host = spec::advance_round_draft(seed, accepted, id, stopped, kVocab);
            if (usable[seed.window] != seed.width) host.frontier.ready = false;
            const auto expected = spec::expect_draft_ring_next(seed, top, keep, usable, stop_spans[seed.window], kVocab);
            check(same_next(host, expected), "expect == host finish", round, lane);
            check(entry.next.frontier.ready == host.frontier.ready, "ready == host ready", round, lane);
            check(entry.keep == keep[seed.window], "keep", round, lane);
            check(spec::reconcile_draft_ring(entry, expected, keep[seed.window]), "reconcile", round, lane);
            if (!host.frontier.ready) continue;
            ++ready_lanes;
            check(same_next(entry.next, host), "next bitwise", round, lane);
            // Host packing of anchor + chained drafts (PackRoundTokens over the drafter's picks).
            std::vector<unsigned> packed{host.frontier.anchor};
            unsigned limit = std::min(host.frontier.depth, kStride);
            limit = std::min(limit, strix::exec::kResidentDraftVerifyRows - 1U);
            for (unsigned i = 0; i < limit; ++i) {
                const auto& pick = drafts[std::size_t{lane} * kStride + i];
                if (pick.failure != 0U || pick.token >= kVocab) break;
                packed.push_back(pick.token);
            }
            check(entry.usable == packed.size() && std::equal(packed.begin(), packed.end(), entry.ids), "chained ids",
                  round, lane);
            // A new admission on this slot never takes the stale entry.
            spec::RoundFrontier take = host.frontier;
            take.lease = lease[seed.slot] + 1U;
            check(!spec::matches_round_draft(entry.next.frontier, take, 1U), "stale lease", round, lane);
            ++stale_checks;
            // A corrupted entry fails the reconcile.
            auto corrupt = entry;
            corrupt.next.frontier.position += 1U;
            check(!spec::reconcile_draft_ring(corrupt, expected, keep[seed.window]), "corrupt", round, lane);
            ++corrupt_checks;
        }
        for (unsigned w = 0; w < windows; ++w) position[slots[w]] += keep[w];
    }
    std::printf("draft-input-ring: ready_lanes=%u stale=%u corrupt=%u failures=%d\n", ready_lanes, stale_checks,
                corrupt_checks, failures);
    return failures == 0 && ready_lanes > 1000U ? EXIT_SUCCESS : EXIT_FAILURE;
}

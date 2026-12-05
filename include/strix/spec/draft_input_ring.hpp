#pragma once

// Device ring of the drafter's next inputs (STRIX_SPEC_LAGGED_COMMIT, EXACT, default off).
//
// After a resident round N the device already holds everything round N+1's drafter needs: the greedy prefix (keep)
// of each verify window, the bonus token (the target pick at the last kept row), the accepted tap rows and the next
// frontier (spec::advance_round_draft over the round's seed), and the chained drafts the drafter proposed for N+1.
// The ring copies them per lane slot into one of kDraftRingDepth entries, so a lagged round N+1 can read its inputs
// while round N is still unread on the host. The host finish of round N only reconciles the newest entry against
// the reply it reads (expect_draft_ring_entry); a lane that does not match is dropped from the ring and takes the
// synchronous path.
//
// This header is backend-neutral and host-testable: the writer runs on the device as a pointwise transform and on
// the host in the reference test.

#include "strix/exec/descriptor.hpp"
#include "strix/spec/round_frontier.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_DRAFT_RING_HD __host__ __device__
#else
#define STRIX_DRAFT_RING_HD
#endif

namespace strix::spec {

inline constexpr unsigned kDraftRingDepth = 2U;

// One lane's drafter inputs for the next round. ids[0] is the bonus anchor, ids[1..usable) the chained drafts.
struct DraftRingEntry {
    RoundDraftNext next{};
    std::uint32_t keep = 0U;
    std::uint32_t bonus = 0U;
    std::uint32_t usable = 0U;
    std::uint32_t ids[exec::kResidentDraftVerifyRows]{};
};

// Entry of the lane whose window trait is `window` (WindowAdvancePicks: picks per row, window_start / window_keep per
// window lane, draft(drafter lane, i) the i-th chained draft or a token >= vocabulary when there is none). `next` is
// the drafter's advanced frontier for this lane; the entry stays not ready when it disagrees with the window.
template <class Window>
STRIX_DRAFT_RING_HD constexpr DraftRingEntry make_draft_ring_entry(const Window& window, const RoundDraftSeed& seed,
                                                                    unsigned lane, const RoundDraftNext& next,
                                                                    unsigned vocabulary) {
    DraftRingEntry entry{};
    entry.next = next;
    const unsigned start = window.window_start(seed.window);
    const unsigned end = window.window_start(seed.window + 1U);
    const unsigned keep = window.window_keep(seed.window);
    entry.keep = keep;
    entry.bonus = keep != 0U && end > start && keep <= end - start ? static_cast<unsigned>(window(start + keep - 1U))
                                                                   : vocabulary;
    const bool agrees = next.frontier.ready && start == seed.row && end - start == seed.width &&
                        next.frontier.anchor == entry.bonus && next.context.tap_rows == keep;
    if (!agrees) {
        entry.next.frontier.ready = false;
        return entry;
    }
    entry.ids[entry.usable++] = entry.bonus;
    unsigned limit = next.frontier.depth;
    if (limit >= exec::kResidentDraftVerifyRows) limit = exec::kResidentDraftVerifyRows - 1U;
    for (unsigned i = 0U; i < limit; ++i) {
        const unsigned token = window.draft(lane, i);
        if (token >= vocabulary) break;
        entry.ids[entry.usable++] = token;
    }
    return entry;
}

struct DraftRingView {
    DraftRingEntry* entries = nullptr;
    std::uint32_t* head = nullptr;  // rounds written so far; the newest entry is at (head - 1) % kDraftRingDepth
    unsigned slots = 0U;

    [[nodiscard]] STRIX_DRAFT_RING_HD DraftRingEntry& at(unsigned slot, std::uint32_t round) const {
        return entries[std::size_t{round % kDraftRingDepth} * slots + slot];
    }
};

// Pointwise over the drafter lanes of the round: the seed maps a drafter lane to its window and slot.
template <class Window>
struct WriteDraftRing {
    const RoundDraftSeed* seeds;
    const RoundDraftNext* next;
    Window window;
    DraftRingView ring;
    unsigned vocabulary;
    unsigned lanes;

    STRIX_DRAFT_RING_HD void operator()(std::size_t lane) const {
        if (lane >= lanes) return;
        const auto& seed = seeds[lane];
        if (seed.width == 0U || seed.slot >= ring.slots) return;
        ring.at(seed.slot, *ring.head) =
            make_draft_ring_entry(window, seed, static_cast<unsigned>(lane), next[lane], vocabulary);
    }
};

// One element after WriteDraftRing on the same stream: publishes the entries just written.
struct AdvanceDraftRingHead {
    std::uint32_t* head;
    STRIX_DRAFT_RING_HD void operator()(std::size_t) const { ++*head; }
};

// What the host reads from round N's reply for one drafter lane (top/keep/usable per window, the window's stop
// ids): the same successor the drafter's host path computes (observe of the reply, then the finish reset of a lane
// whose window was not fully usable).
[[nodiscard]] constexpr RoundDraftNext expect_draft_ring_next(const RoundDraftSeed& seed, std::span<const unsigned> top,
                                                              std::span<const unsigned> keep,
                                                              std::span<const unsigned> usable,
                                                              std::span<const unsigned> stops, unsigned vocabulary) {
    if (seed.width == 0U) return {{}, {}, seed.slot};
    const unsigned accepted = usable[seed.window] == seed.width ? keep[seed.window] : 0U;
    const unsigned id = accepted > 0U && accepted <= seed.width ? top[seed.row + accepted - 1U] : vocabulary;
    bool stopped = false;
    for (const auto stop : stops) stopped = stopped || stop == id;
    auto next = advance_round_draft(seed, accepted, id, stopped, vocabulary);
    if (usable[seed.window] != seed.width) next.frontier.ready = false;
    return next;
}

[[nodiscard]] constexpr bool same_round_draft_next(const RoundDraftNext& a, const RoundDraftNext& b) noexcept {
    return a.context.taps == b.context.taps && a.context.tap_begin == b.context.tap_begin &&
           a.context.tap_rows == b.context.tap_rows && a.context.frontier == b.context.frontier &&
           a.context.anchor == b.context.anchor && a.context.clear_failure == b.context.clear_failure &&
           a.frontier == b.frontier && a.slot == b.slot;
}

// Host check of the newest ring entry against the reply read for the lane. A ready entry must equal the host's
// successor bitwise and carry the bonus as its anchor; a not-ready entry is always safe (the lane reads
// synchronously).
[[nodiscard]] constexpr bool reconcile_draft_ring(const DraftRingEntry& entry, const RoundDraftNext& expected,
                                                  unsigned keep) noexcept {
    if (!entry.next.frontier.ready) return true;
    return expected.frontier.ready && same_round_draft_next(entry.next, expected) && entry.keep == keep &&
           entry.usable != 0U && entry.ids[0] == expected.frontier.anchor && entry.bonus == entry.ids[0];
}

}  // namespace strix::spec

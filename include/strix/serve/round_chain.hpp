#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/session/slot_rows.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace strix::serve {

// STRIX_SERVE_ROUND_CHAIN (exact "1", default OFF): the chained served round of a managed cohort.
//
// A managed cohort (lanes admitted per slot, the served route) runs a drafted round as two device submissions with the
// host between them: the scheduler grants the proposals, the drafter runs, the host reads the drafts, builds the verify
// rows and submits the target program, reads the kept prefixes, commits, and only then grants the next draft. The
// speculative round program (serve/speculative_round.hpp) already holds the other form: ONE captured program per round
// with the target rows, the head, the device greedy prefix, the reply event, the device advance of every lane's
// drafter frontier (kept rows + bonus token) and the successor draft, so round N+1's proposals are computed while the
// host reads round N's reply, commits and plans. A managed cohort declined that program because its next round was
// priced at the scheduler boundary: a draft in the verify tail would run before the price chose that round's shape.
//
// A fixed-depth round has no price: every live lane is offered K drafts (STRIX_SERVE_FIXED_DEPTH with an explicit
// band). Inside that band this switch admits the successor draft into the verify program, under one more rule that
// keeps the capture cost bounded: the round program is keyed by its lane set and row counts, so it is admitted only
// once the same shape (the same slots with the same rows, in the same order) ran `settle_rounds` whole rounds in a
// row. A cohort that is still admitting or draining lanes keeps the two-submission round (its bucketed target
// graphs replay at every width, nothing is captured per shape). A missed successor (the next grant does not match the
// device frontier) falls back to the foreground draft from committed taps, the incumbent path. A miss rebuilds the
// drafter context of every lane of that round, so each settled stretch ends with one wasted successor and one full
// context projection: the chain pays on cohorts whose lanes stay together, not on staggered ones.
//
// Scheduling only: the verify rows run the same target program and the drafts are proposals, so generated ids do not
// depend on the switch where verify rows are width-invariant (EXACT is never chained: FAST/TURBO only).
struct RoundChain {
    static constexpr auto control = "STRIX_SERVE_ROUND_CHAIN";
    static constexpr unsigned settle_rounds = 3U;

    [[nodiscard]] static bool requested() {
        static const bool on = envcfg::flag(control, false, EnvFlagMatch::exact);
        return on;
    }

    enum class Decision : unsigned {
        chain = 0,        // the successor draft joins this round's program
        off,              // switch unset
        tier,             // EXACT (and any tier that is not FAST/TURBO) keeps its round
        wide_bound,       // the proposer is bound to the padded wide round, which owns its own successor
        not_fixed_depth,  // no explicit fixed-depth band, or the round is wider than the band
        single_lane,      // fewer than two lanes (the singleton route chains through its own owner)
        unsettled,        // the shape has not yet repeated settle_rounds times
        backend,          // a backend whose full-step program owns one binding per width keeps its round
        count
    };

    [[nodiscard]] static constexpr const char* name(Decision decision) noexcept {
        constexpr std::array<const char*, static_cast<std::size_t>(Decision::count)> names{
            "chain", "off", "tier", "wide-bound", "not-fixed-depth", "single-lane", "unsettled", "backend"};
        return names[static_cast<std::size_t>(decision)];
    }

    // The rows a fixed-depth round of `width` lanes needs: width x (K + 1), the band rule of FixedServeDepth::in_band
    // (kept here as plain arithmetic so the policy has no dependency on the cohort backend header).
    static constexpr std::uint32_t fixed_lane_rows = 8U;
    static constexpr std::uint32_t every_width = 0xffffffffU;
    [[nodiscard]] static constexpr bool in_band(std::size_t width, std::uint32_t band_rows) noexcept {
        return band_rows != 0U && static_cast<std::uint64_t>(width) * fixed_lane_rows <= band_rows;
    }

    // Order-sensitive digest of the round shape (FNV-1a over slot, rows): two rounds are the same shape when the same
    // slots verify the same number of rows in the same order. Never 0.
    [[nodiscard]] static constexpr std::uint64_t shape(std::span<const session::SlotRows> windows) noexcept {
        std::uint64_t hash = 0xcbf29ce484222325ULL;
        const auto mix = [&](std::uint32_t word) {
            for (unsigned byte = 0U; byte < 4U; ++byte) {
                hash ^= (word >> (8U * byte)) & 0xffU;
                hash *= 0x100000001b3ULL;
            }
        };
        mix(static_cast<std::uint32_t>(windows.size()));
        for (const auto& window : windows) {
            mix(window.slot);
            mix(window.rows);
        }
        return hash != 0U ? hash : 1U;
    }
};

// One gate per served proposer. observe() is called once for every whole host-fed drafted round, before its program
// is submitted, with the round's verify windows; the returned decision says whether that round's program carries the
// successor draft. settle_successor() accounts for each launch once, including a successor with no grant.
class RoundChainGate {
public:
    struct Counters {
        std::uint64_t rounds = 0U;      // rounds observed
        std::uint64_t chained = 0U;     // rounds admitted to the chained program
        std::uint64_t prepared = 0U;    // of those, rounds whose drafter bound a successor
        std::uint64_t launched = 0U;    // of those, rounds whose program ran with the successor
        std::uint64_t reused = 0U;      // successors the next grant consumed
        std::uint64_t missed = 0U;      // successors only partly used or discarded
        std::uint64_t shapes = 0U;      // distinct settled stretches (one program capture each, at most)
        std::array<std::uint64_t, static_cast<std::size_t>(RoundChain::Decision::count)> declined{};
    };

    constexpr RoundChainGate() noexcept = default;
    // `band_rows`: the explicit fixed-depth band (0: none; RoundChain::every_width: every width).
    // `backend_ok`: false where a chained round would replace the width's host-fed full-step binding (HIP).
    constexpr RoundChainGate(bool requested, profile::Name tier, bool wide_round, std::uint32_t band,
                             unsigned settle_count = RoundChain::settle_rounds, bool backend_ok = true) noexcept
        : requested_(requested), tier_ok_(tier == profile::Name::fast || tier == profile::Name::turbo),
          wide_bound_(wide_round), backend_ok_(backend_ok), band_rows_(band),
          settle_(settle_count == 0U ? 1U : settle_count) {}

    // The static part of the decision (what the startup receipt reports).
    [[nodiscard]] constexpr RoundChain::Decision bound() const noexcept {
        using Decision = RoundChain::Decision;
        return !requested_ ? Decision::off : !backend_ok_ ? Decision::backend : !tier_ok_ ? Decision::tier
            : wide_bound_ ? Decision::wide_bound
            : band_rows_ == 0U ? Decision::not_fixed_depth : Decision::chain;
    }
    [[nodiscard]] constexpr bool active() const noexcept { return bound() == RoundChain::Decision::chain; }

    constexpr RoundChain::Decision observe(std::span<const session::SlotRows> windows) noexcept {
        using Decision = RoundChain::Decision;
        ++counters_.rounds;
        auto decision = bound();
        if (decision == Decision::chain) {
            if (windows.size() < 2U) decision = Decision::single_lane;
            else if (!RoundChain::in_band(windows.size(), band_rows_)) decision = Decision::not_fixed_depth;
            // A fixed-depth round verifies K + 1 rows on every lane; a plain or trimmed round is not one.
            for (const auto& window : windows)
                if (window.rows != RoundChain::fixed_lane_rows) decision = Decision::not_fixed_depth;
        }
        if (decision != Decision::chain) {
            // A round outside the chain breaks the stretch: the next shape settles again from its first round.
            shape_ = 0U;
            streak_ = 0U;
            return declined(decision);
        }
        const auto shape = RoundChain::shape(windows);
        if (shape != shape_) {
            shape_ = shape;
            streak_ = 1U;
            in_stretch_ = false;
        } else if (streak_ < settle_) {
            ++streak_;
        }
        if (streak_ < settle_) return declined(Decision::unsettled);
        if (!in_stretch_) {
            in_stretch_ = true;
            ++counters_.shapes;
        }
        ++counters_.chained;
        return Decision::chain;
    }

    // The drafter bound (or declined) the successor of the round observe() just admitted.
    constexpr void prepared(bool successor_bound) noexcept {
        if (successor_bound) ++counters_.prepared;
    }
    // The chained program was launched with its successor.
    constexpr void launched() noexcept {
        settle_successor(false);
        successor_pending_ = true;
        ++counters_.launched;
    }
    [[nodiscard]] constexpr bool successor_pending() const noexcept { return successor_pending_; }

    constexpr void settle_successor(bool fully_reused) noexcept {
        if (!successor_pending_) return;
        successor_pending_ = false;
        if (fully_reused) {
            ++counters_.reused;
            return;
        }
        ++counters_.missed;
        // The lanes moved under a settled shape (a lane ended, stopped or was re-leased): settle again.
        shape_ = 0U;
        streak_ = 0U;
        in_stretch_ = false;
    }

    [[nodiscard]] constexpr const Counters& counters() const noexcept { return counters_; }
    [[nodiscard]] constexpr unsigned settle() const noexcept { return settle_; }
    [[nodiscard]] constexpr std::uint32_t band_rows() const noexcept { return band_rows_; }

    [[nodiscard]] std::string startup_receipt() const {
        const auto decision = bound();
        return std::string("strix-round-chain/v1 state=") + (decision == RoundChain::Decision::chain ? "on" : "off") +
               " reason=" + (decision == RoundChain::Decision::chain ? "none" : RoundChain::name(decision)) +
               " settle_rounds=" + std::to_string(settle_) + " band_rows=" +
               (band_rows_ == RoundChain::every_width ? std::string("all") : std::to_string(band_rows_));
    }
    [[nodiscard]] std::string final_receipt() const {
        using Decision = RoundChain::Decision;
        const auto at = [&](Decision decision) {
            return std::to_string(counters_.declined[static_cast<std::size_t>(decision)]);
        };
        return "strix-round-chain/v1 rounds=" + std::to_string(counters_.rounds) + " chained=" +
               std::to_string(counters_.chained) + " prepared=" + std::to_string(counters_.prepared) + " launched=" + std::to_string(counters_.launched) + " reused=" +
               std::to_string(counters_.reused) + " missed=" + std::to_string(counters_.missed) + " stretches=" +
               std::to_string(counters_.shapes) + " unsettled=" + at(Decision::unsettled) + " not_fixed_depth=" +
               at(Decision::not_fixed_depth) + " single_lane=" + at(Decision::single_lane);
    }

private:
    constexpr RoundChain::Decision declined(RoundChain::Decision decision) noexcept {
        ++counters_.declined[static_cast<std::size_t>(decision)];
        if (decision != RoundChain::Decision::unsettled) in_stretch_ = false;
        return decision;
    }

    bool requested_ = false;
    bool tier_ok_ = false;
    bool wide_bound_ = false;
    bool backend_ok_ = true;
    std::uint32_t band_rows_ = 0U;
    unsigned settle_ = RoundChain::settle_rounds;
    std::uint64_t shape_ = 0U;
    unsigned streak_ = 0U;
    bool in_stretch_ = false;
    bool successor_pending_ = false;
    Counters counters_{};
};

}  // namespace strix::serve

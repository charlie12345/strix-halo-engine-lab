#pragma once

// Lagged commit of the served speculative round (STRIX_SPEC_LAGGED_COMMIT, EXACT, default off).
//
// Round N's reply (picks, device greedy prefixes) lands in one of two pinned reply slots. With the switch on, the
// host may enqueue round N+1 from the device-resident next inputs before it reads round N, and reads round N only
// afterwards. Committed token ids stay bitwise those of the synchronous path: the device prefix is the same accept
// decision, and a lane the host later finds stopped inside round N has its round N+1 window cancelled (keep 0)
// through CohortBackend::commit_or_abort, which only a backend with aborts_verify_lanes() accepts.
//
// LaggedCommitGate decides, before the next round is enqueued, whether the unread round may stay in flight. It
// blocks (reads synchronously) when: the lag bound is reached, a stop can fire in the window and the backend
// cannot cancel the overrun, max-tokens ends inside the window, cohort membership changes, an error is pending,
// or the device path does not cover the round. This file is backend-neutral and host-testable.

#include "strix/attn/decode_plan.hpp"
#include "strix/env_flags.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace strix::serve {

// Input id of a lagged round's row whose value the device resolves from the unread round before it (the anchor at
// committed + keep_N and the draft rows of the device ring). The host never commits it: the round's resolved inputs
// replace it when the round is read (CohortBackend::resident_round_inputs).
inline constexpr std::uint32_t kLagPlaceholderId = 0xFFFFFFFFU;

inline bool spec_lagged_commit_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SPEC_LAGGED_COMMIT", false, EnvFlagMatch::exact);
    return enabled;
}

enum class LagBlock : unsigned { none, lag_bound, stop_window, max_tokens, membership, error, uncovered, band_edge };
inline constexpr unsigned kLagBlockCount = static_cast<unsigned>(LagBlock::band_edge) + 1U;

[[nodiscard]] constexpr const char* lag_block_name(LagBlock block) noexcept {
    switch (block) {
    case LagBlock::none: return "none";
    case LagBlock::lag_bound: return "lag_bound";
    case LagBlock::stop_window: return "stop_window";
    case LagBlock::max_tokens: return "max_tokens";
    case LagBlock::membership: return "membership";
    case LagBlock::error: return "error";
    case LagBlock::uncovered: return "uncovered";
    case LagBlock::band_edge: return "band_edge";
    }
    return "unknown";
}

// What the host knows about the cohort when it is about to enqueue the next round.
struct LagRoundView {
    bool covered = false;              // the device prepared the next round's inputs (accepted, bonus, draft input)
    bool error = false;                // a failed decision or submission is pending
    bool membership_changes = false;   // an admit or evict happens before the next round
    bool stop_tokens = false;          // some lane has EOS / stop ids that can fire on any token
    bool rollback = false;             // the backend cancels whole verify windows (aborts_verify_lanes)
    unsigned min_tokens_left = ~0U;    // smallest remaining max-tokens budget over the lanes (committed view)
    unsigned window_rows = 0U;         // rows one round can commit per lane (draft + bonus)
    bool plan_by_band = false;         // the backend's attention plan / graph key reads the host context band
    unsigned plan_last_key = 0U;       // max over lanes of the committed attention end (exclusive)
};

// The attention plan of a round is a function of attn::DecodeRequestShape, whose only position-dependent input is
// last_key (max exclusive end over lanes) through context_band(). With `unread` rounds in flight, each lane's end
// for the next round lies in [committed_end, committed_end + (unread + 1) * window_rows]; context_band is monotone,
// so if the band of the lower and the upper bound of the max agree, every keep (0..window per unread round and
// lane) yields the same band, graph key, key bound and plan as the host upper bound.
[[nodiscard]] constexpr unsigned lag_plan_upper_key(unsigned committed_last_key, unsigned unread,
                                                    unsigned window_rows) noexcept {
    const auto span = std::uint64_t{unread + 1U} * window_rows;
    const auto end = std::uint64_t{committed_last_key} + span;
    return end > UINT32_MAX ? UINT32_MAX : static_cast<unsigned>(end);
}

[[nodiscard]] constexpr bool lag_plan_band_stable(unsigned committed_last_key, unsigned unread,
                                                  unsigned window_rows) noexcept {
    attn::DecodeRequestShape lo, hi;
    lo.last_key = committed_last_key;
    hi.last_key = lag_plan_upper_key(committed_last_key, unread, window_rows);
    return committed_last_key != 0U && lo.context_band() == hi.context_band();
}

// The reply waits of one synchronous resident round on this thread (P3a: a read counts as a fence wait only when
// the host really blocked). begin() before the round; wait_reply() notes each read; blocked() is true when a read
// blocked or none was noted (a backend that does not report counts as waited).
class ResidentReplyWaits {
public:
    void begin() noexcept {
        seen_ = false;
        blocked_ = false;
    }
    void note(bool blocked) noexcept {
        seen_ = true;
        blocked_ = blocked_ || blocked;
    }
    [[nodiscard]] bool blocked() const noexcept { return !seen_ || blocked_; }

private:
    bool seen_ = false, blocked_ = false;
};

[[nodiscard]] inline ResidentReplyWaits& resident_reply_waits() noexcept {
    static thread_local ResidentReplyWaits waits;
    return waits;
}

class LaggedCommitGate {
public:
    static constexpr unsigned kSlots = 2U;  // double-buffered reply slots

    // lag_bound: consecutive lagged rounds before one synchronous read (bounds host/device drift).
    explicit LaggedCommitGate(bool enabled, unsigned lag_bound = 64U) noexcept : enabled_(enabled), bound_(lag_bound) {}

    // Decision for the round that is enqueued next while unread() rounds are in flight.
    [[nodiscard]] LagBlock decide(const LagRoundView& view) const noexcept {
        if (!enabled_ || bound_ == 0U || !view.covered) return LagBlock::uncovered;
        if (view.error) return LagBlock::error;
        if (view.membership_changes) return LagBlock::membership;
        if (unread_ >= kSlots || streak_ >= bound_) return LagBlock::lag_bound;
        // The unread rounds can end a budget, which would make the next round an overrun.
        if (view.min_tokens_left <= unread_ * view.window_rows) return LagBlock::max_tokens;
        if (view.stop_tokens && !view.rollback) return LagBlock::stop_window;
        if (view.plan_by_band && !lag_plan_band_stable(view.plan_last_key, unread_, view.window_rows))
            return LagBlock::band_edge;
        return LagBlock::none;
    }

    // A round was enqueued into the free reply slot.
    unsigned enqueued() {
        if (unread_ >= kSlots) throw std::logic_error("lagged commit: no free reply slot");
        const unsigned slot = head_;
        head_ = (head_ + 1U) % kSlots;
        ++unread_;
        return slot;
    }

    // The oldest unread round was read; `blocked` is true when the host waited on its fence.
    unsigned consumed(bool blocked) {
        if (unread_ == 0U) throw std::logic_error("lagged commit: no reply in flight");
        const unsigned slot = (head_ + kSlots - unread_) % kSlots;
        --unread_;
        ++rounds_;
        if (blocked) {
            ++fence_waits_;
            streak_ = 0U;
        } else {
            ++streak_;
        }
        return slot;
    }

    // A failed submission or read dropped every unread round.
    void drop_unread() noexcept {
        unread_ = 0U;
        streak_ = 0U;
    }

    [[nodiscard]] unsigned unread() const noexcept { return unread_; }
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] std::uint64_t rounds() const noexcept { return rounds_; }
    [[nodiscard]] std::uint64_t fence_waits() const noexcept { return fence_waits_; }

private:
    bool enabled_;
    unsigned bound_;
    unsigned head_ = 0U, unread_ = 0U, streak_ = 0U;
    std::uint64_t rounds_ = 0U, fence_waits_ = 0U;
};

}  // namespace strix::serve

#pragma once
// Which positions of the committed post-mix tap plane (src/spec/dflash/post_mix_target.hpp) hold all their taps
// (shared, host). A target computes rows ahead of its committed frontier: a verify window computes 1 + candidates
// rows and commits only the accepted prefix, a tiled prompt block computes every tapped layer of T rows before the
// next layer. The ledger records, per position at or after the committed frontier, which tapped layers have been
// stored; commit_through(end) publishes [committed, end) when each of those positions holds all its taps and drops
// every position after `end` (rows the target computed and did not commit: their next computation stores them again).
//
// Sequence rules:
//   - a tap of a position below the committed frontier rewinds the frontier to it (the plane keeps the positions
//     before it: the target resumed its own sequence there);
//   - a tap of position 0 that the ledger already holds, or any tap of position 0 after a commit, starts a new sequence
//     (restart() is reported: the caller clears its failure word) and reopens a closed ledger;
//   - a position at or past the capacity, a commit over a position that misses a tap, and a commit behind the
//     frontier close the ledger until the next sequence. closed() names the reason; a closed ledger stores nothing.
//
// Windowed plane (commit_through(end, window), serves(anchor, window)): a drafter with a sliding context of `window`
// rows reads only the positions [anchor - window, anchor) of the plane, so a target need not tap every row it
// commits: a tiled prompt block taps its last rows (prefill_tap_rows), a restored prefix taps none. The ledger
// then keeps base(): the lowest position such that every position of [base, committed) holds all its taps. A
// committed position without its taps does not close a windowed ledger; it raises the base, and the plane serves an
// anchor again once the held rows cover its window (serves()). A windowed commit behind the frontier (the target
// resumed its sequence at a restored position without computing a row) rewinds like a tap below the frontier: the
// plane keeps the positions before it. Position 0 keeps its meaning as the sequence start, so a block that begins at
// position 0 always taps that row.
// Home: shared (strix::spec::dflash).
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::spec::dflash {

class PostMixTapLedger {
public:
    enum class Capture : std::uint8_t {
        ignore,   // closed: store nothing
        store,    // store the tap
        restart,  // a new sequence starts at position 0: clear the failure word, then store the tap
    };

    PostMixTapLedger(unsigned taps, std::uint64_t capacity) : taps_(taps), capacity_(capacity) {
        if (taps == 0U || taps > 32U || capacity == 0U)
            throw std::invalid_argument("post-mix tap ledger: 1 to 32 taps and a nonzero capacity");
        all_ = taps == 32U ? ~0U : (1U << taps) - 1U;
    }

    // Before the tap of column block `index` at `position` is stored.
    [[nodiscard]] Capture capture(unsigned index, std::uint64_t position) {
        if (index >= taps_) throw std::invalid_argument("post-mix tap ledger: the tap index is outside the plane");
        const auto bit = 1U << index;
        Capture verdict = Capture::store;
        if (position == 0U && (committed_ != 0U || (!pending_.empty() && (pending_.front() & bit) != 0U))) {
            committed_ = 0U;
            base_ = 0U;
            ++generation_;
            pending_.clear();
            closed_.clear();
            verdict = Capture::restart;
        } else if (!closed_.empty()) {
            return Capture::ignore;
        } else if (position < committed_) {
            committed_ = position;
            if (base_ > position) base_ = position;  // nothing below the resumed position is held
            ++generation_;
            pending_.clear();
        }
        if (position >= capacity_) {
            close("the tap plane capacity is exhausted");
            return Capture::ignore;
        }
        const auto offset = static_cast<std::size_t>(position - committed_);
        if (offset >= pending_.size()) pending_.resize(offset + 1U, 0U);
        pending_[offset] |= bit;
        return verdict;
    }

    // The target committed every position below `end`. False when the ledger is (or becomes) closed.
    bool commit_through(std::uint64_t end) {
        if (!closed_.empty()) return false;
        if (end < committed_) {
            close("the committed frontier moved behind the tap plane");
            return false;
        }
        const auto rows = static_cast<std::size_t>(end - committed_);
        for (std::size_t i = 0U; i < rows; ++i)
            if (i >= pending_.size() || pending_[i] != all_) {
                close(i < pending_.size() && pending_[i] != 0U ? "a committed position misses a tapped layer"
                                                                : "a committed position has no taps");
                return false;
            }
        committed_ = end;
        pending_.clear();
        return true;
    }
    // The windowed commit: every position below `end` is committed, whether or not it was tapped. The positions of
    // [committed, end) that end the range and hold all their taps join the held rows; an untapped or partly tapped
    // position before them raises base() past it. `window` 0 (a drafter that reads the whole context) is the strict
    // commit above. False only when the ledger is (or becomes) closed.
    bool commit_through(std::uint64_t end, std::uint64_t window) {
        if (window == 0U) return commit_through(end);
        if (!closed_.empty()) return false;
        if (end < committed_) {
            // The target resumed its own sequence at `end` (a restored prefix): the rows below it stay held.
            committed_ = end;
            if (base_ > end) base_ = end;
            ++generation_;
            pending_.clear();
            return true;
        }
        const auto rows = static_cast<std::size_t>(end - committed_);
        std::size_t held = rows;  // offset of the first row of the complete suffix
        while (held != 0U && held - 1U < pending_.size() && pending_[held - 1U] == all_) --held;
        if (held != 0U) {
            base_ = committed_ + held;
            ++generation_;  // rows a reader may have taken as held are not
        }
        committed_ = end;
        pending_.clear();
        return true;
    }
    // A draft anchored at `anchor` reads the plane rows [anchor - window, anchor) (window 0: every row below the
    // anchor): the plane serves it when it is committed exactly to the anchor and holds those rows.
    [[nodiscard]] bool serves(std::uint64_t anchor, std::uint64_t window) const noexcept {
        return closed_.empty() && committed_ == anchor && base_ <= window_floor(anchor, window);
    }
    [[nodiscard]] static constexpr std::uint64_t window_floor(std::uint64_t anchor, std::uint64_t window) noexcept {
        return window != 0U && anchor > window ? anchor - window : 0U;
    }

    // One position, in order (the serial route's per-row commit).
    bool commit(std::uint64_t position) {
        if (!closed_.empty()) return false;
        if (position != committed_) {
            close("a committed position has no taps");
            return false;
        }
        return commit_through(position + 1U);
    }

    void close(const char* reason) {
        if (closed_.empty()) closed_ = reason;
        pending_.clear();
    }

    [[nodiscard]] std::uint64_t committed() const noexcept { return committed_; }
    // The lowest position such that every position of [base, committed) holds all its taps.
    [[nodiscard]] std::uint64_t base() const noexcept { return base_; }
    // Changes whenever a committed row of the plane may have been replaced or dropped: a new sequence, a frontier
    // that rewound, a commit that raised the base. A reader that projected rows of the plane keeps them while the
    // generation it read them under still holds; plain commits of new rows do not change it.
    [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }
    [[nodiscard]] std::uint64_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] const std::string& closed() const noexcept { return closed_; }
    // Positions after the frontier that hold at least one tap (diagnostics and tests).
    [[nodiscard]] std::size_t pending_rows() const noexcept { return pending_.size(); }
    [[nodiscard]] bool complete(std::uint64_t position) const noexcept {
        return position >= committed_ && position - committed_ < pending_.size() &&
               pending_[static_cast<std::size_t>(position - committed_)] == all_;
    }

private:
    unsigned taps_;
    std::uint64_t capacity_;
    std::uint32_t all_ = 0U;
    std::uint64_t committed_ = 0U, base_ = 0U, generation_ = 0U;
    std::vector<std::uint32_t> pending_;  // [position - committed_] -> stored taps
    std::string closed_;
};

// The rows of one computed block a windowed plane needs: a block of `rows` rows whose row 0 sits at `first_position`
// taps its rows from the returned index on (its last `keep` rows; every row when it has no more), and row 0 as well
// when the block starts the sequence (position 0, PostMixTapLedger's restart). `keep` 0: every row.
// The union over consecutive blocks holds the last `keep` rows before any block end, so a prompt of any length leaves
// the plane serving the anchors after it.
struct PrefillTapRows {
    std::uint32_t first = 0U;   // rows [first, rows) are tapped
    bool sequence_start = false;  // row 0 is tapped too (first != 0 and the block starts at position 0)
};
[[nodiscard]] constexpr PrefillTapRows prefill_tap_rows(std::uint64_t first_position, std::uint32_t rows,
                                                        std::uint64_t keep) noexcept {
    PrefillTapRows out;
    out.first = keep != 0U && rows > keep ? static_cast<std::uint32_t>(rows - keep) : 0U;
    out.sequence_start = out.first != 0U && first_position == 0U;
    return out;
}

// Stream order of the plane's producers before a drafter read, and whether its failure word must be read again.
// Taps arrive on the target's producer streams; the drafter reads the plane on its own stream. note() records a
// producer that enqueued a tap (or a failure-word clear); order() hands each producer noted since the last order() to
// `wait` once (the caller makes its stream wait for the producer's queued work: a device-side event wait, no host
// stall) and forgets them. A producer that is the reader's own stream is never handed out (stream order holds).
// stale() is true while a tap stored since the last read of the failure word may have changed it; read() marks the
// word read. A word read clean stays clean until the next tap, so a commit that stored nothing needs no readback.
// Home: shared (strix::spec::dflash), host.
template <class Stream>
class PostMixProducerFence {
public:
    explicit PostMixProducerFence(Stream reader) : reader_(reader) {}

    void note(Stream producer) {
        stale_ = true;
        if (producer == reader_) return;
        for (const auto& known : producers_)
            if (known == producer) return;
        producers_.push_back(producer);
    }
    template <class Wait>
    void order(Wait&& wait) {
        for (const auto& producer : producers_) wait(producer);
        producers_.clear();
    }
    [[nodiscard]] bool stale() const noexcept { return stale_; }
    void read() noexcept { stale_ = false; }
    [[nodiscard]] std::size_t pending() const noexcept { return producers_.size(); }

private:
    Stream reader_;
    std::vector<Stream> producers_;
    bool stale_ = true;  // the word is unread at construction
};

}  // namespace strix::spec::dflash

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
// Home: shared (strix::spec::dflash).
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
            pending_.clear();
            closed_.clear();
            verdict = Capture::restart;
        } else if (!closed_.empty()) {
            return Capture::ignore;
        } else if (position < committed_) {
            committed_ = position;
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
    std::uint64_t committed_ = 0U;
    std::vector<std::uint32_t> pending_;  // [position - committed_] -> stored taps
    std::string closed_;
};

}  // namespace strix::spec::dflash

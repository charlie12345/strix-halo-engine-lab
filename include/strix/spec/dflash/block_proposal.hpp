#pragma once
// A block drafter as the external proposal source of a greedy verify window (spec::BlockProposer,
// strix/spec/verify/block_proposer.hpp). Shared, host, backend-neutral: the drafter is reached through a small
// operations type, so the HIP post-mix drafter (src/spec/dflash/post_mix_drafter.hip) and a host test bind the same
// controller.
//
// Drafter operations (`Ops`):
//   bool commit_through(std::uint64_t end)     the target committed every position below `end`; false: no draft can be
//                                              read from the plane (closed(), unhealthy taps)
//   std::string closed()                       why commit_through refused (empty while it serves)
//   void restart(std::uint32_t anchor, std::uint64_t position)   the drafter's sequence starts again at the anchor
//   void draft(std::uint32_t depth, std::vector<std::uint32_t>& out)   at most `depth` ids after the anchor
//   void accept(std::span<const std::uint32_t> emitted)          the ids the target published after the anchor; the
//                                              last one is the next anchor (ChainDrafter::accept)
//   std::uint32_t max_depth()                  ids one draft can hold (block - 1)
// Optional operations (bound when the type has them):
//   void committed_ids(std::uint64_t position, std::span<const std::uint32_t> ids)
//                                              the ids every committed cycle published from `position` on, this
//                                              source's cycles and the others, in stream order and before accept()
//                                              (a head that follows the token stream, e.g. the shortlist head)
//   void round(const spec::BlockCycle& cycle, double cycle_ms)
//                                              a cycle this source drafted: the host wall from the end of its
//                                              proposal to the commit (the verify window and its bookkeeping), for a
//                                              width planner's cost model
//
// Synchronisation. The drafter follows the target only through cycles it drafted: a cycle it drafted and that
// committed from its anchor advances it by accept(); any other cycle (the owner's own drafts, a refused or failed
// cycle, a frontier that moved by itself) leaves it out of step, and its next proposal restarts it at the then
// pending id. A proposal is never made from a plane that does not reach the anchor: then the cycle is the owner's.
//
// EXACT: a proposal only sets how many rows a verify window commits; the emitted ids are the target's selections.
// Home: shared (strix::spec::dflash).
#include "strix/spec/verify/block_proposer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace strix::spec::dflash {

struct BlockProposalStats {
    std::uint64_t rounds = 0U;        // cycles this source drafted and the target committed
    std::uint64_t proposed = 0U;      // ids proposed in those cycles
    std::uint64_t verified = 0U;      // of them, rows the window evaluated
    std::uint64_t accepted = 0U;      // of them, rows the target accepted
    std::uint64_t emitted = 0U;       // ids those cycles published (accepted + 1 per round, less at a stop)
    std::uint64_t restarts = 0U;      // sequence restarts (first proposal included)
    std::uint64_t declined = 0U;      // cycles left to the owner's drafts
    std::uint64_t foreign = 0U;       // committed cycles this source did not draft
    std::vector<std::uint64_t> accepted_histogram;  // [accepted] -> rounds, 0 .. max depth
    std::string closed;               // the last reason a proposal was declined (empty: none)
    bool failed = false;              // the drafter threw: no further proposal

    [[nodiscard]] double tokens_per_round() const noexcept {
        return rounds == 0U ? 0.0 : static_cast<double>(emitted) / static_cast<double>(rounds);
    }
    [[nodiscard]] std::string json() const {
        std::string out = "{\"rounds\":" + std::to_string(rounds) + ",\"proposed\":" + std::to_string(proposed) +
            ",\"verified\":" + std::to_string(verified) + ",\"accepted\":" + std::to_string(accepted) +
            ",\"emitted\":" + std::to_string(emitted) + ",\"restarts\":" + std::to_string(restarts) +
            ",\"declined\":" + std::to_string(declined) + ",\"foreign\":" + std::to_string(foreign) +
            ",\"accepted_histogram\":[";
        for (std::size_t i = 0U; i < accepted_histogram.size(); ++i)
            out += (i ? "," : "") + std::to_string(accepted_histogram[i]);
        char number[64];
        std::snprintf(number, sizeof number, "%.4f", tokens_per_round());
        out += std::string("],\"tokens_per_round\":") + number + ",\"failed\":" + (failed ? "true" : "false") +
               ",\"closed\":\"" + closed + "\"}";
        return out;
    }
};

// Per-row acceptance of the proposals, conditional on the earlier rows accepted: the window owner sizes its window
// with it (external rows). Starts at `prior` with `weight` pseudo-rows per row.
class RowAcceptance {
public:
    RowAcceptance(std::uint32_t rows, double prior = 0.6, double weight = 2.0)
        : reached_(rows, 0.0), accepted_(rows, 0.0), prior_(prior), weight_(weight) {}
    [[nodiscard]] double at(std::uint32_t row) const noexcept {
        if (row >= reached_.size()) return prior_;
        return (accepted_[row] + prior_ * weight_) / (reached_[row] + weight_);
    }
    // `verified` rows were evaluated and the leading `accepted` of them matched.
    void observe(std::uint32_t verified, std::uint32_t accepted) noexcept {
        const auto rows = std::min<std::size_t>(verified, reached_.size());
        for (std::size_t j = 0U; j < rows; ++j) {
            reached_[j] += 1.0;
            if (j < accepted) accepted_[j] += 1.0;
            else break;  // later rows were not conditioned on an accepted predecessor
        }
    }

private:
    std::vector<double> reached_, accepted_;
    double prior_, weight_;
};

template <class Ops>
class BlockProposalController final : public spec::BlockProposer {
public:
    explicit BlockProposalController(Ops ops) : ops_(std::move(ops)), rows_(ops_.max_depth()) {
        stats_.accepted_histogram.assign(std::size_t{ops_.max_depth()} + 1U, 0U);
    }

    void propose(std::uint32_t pending, std::uint64_t position, std::uint32_t depth,
                 spec::BlockProposal& out) override {
        out.clear();
        drafted_ = false;
        if (stats_.failed || depth == 0U) return decline({});
        try {
            if (!ops_.commit_through(position)) return decline(ops_.closed());
            if (!synced_ || anchor_ != position) {
                ops_.restart(pending, position);
                ++stats_.restarts;
                synced_ = true;
                anchor_ = position;
            }
            ops_.draft(std::min(depth, ops_.max_depth()), out.tokens);
        } catch (const std::exception& error) {
            return fail(error.what(), out);
        } catch (...) {
            return fail("the drafter failed", out);
        }
        if (out.tokens.size() > depth) out.tokens.resize(depth);
        if (out.tokens.empty()) return decline("the drafter proposed nothing");
        out.acceptance.resize(out.tokens.size());
        for (std::uint32_t j = 0U; j < out.tokens.size(); ++j) out.acceptance[j] = rows_.at(j);
        drafted_ = true;
        drafted_rows_ = static_cast<std::uint32_t>(out.tokens.size());
        proposed_at_ = std::chrono::steady_clock::now();
    }

    void committed(const spec::BlockCycle& cycle) override {
        const bool ours = drafted_ && cycle.proposed;
        drafted_ = false;
        report_ids(cycle);
        if (ours) report_round(cycle);
        if (!ours) {
            ++stats_.foreign;
            synced_ = false;
            return;
        }
        ++stats_.rounds;
        stats_.proposed += drafted_rows_;
        stats_.verified += cycle.verified;
        stats_.accepted += cycle.accepted;
        stats_.emitted += cycle.emitted.size();
        ++stats_.accepted_histogram[std::min<std::size_t>(cycle.accepted, stats_.accepted_histogram.size() - 1U)];
        rows_.observe(cycle.verified, cycle.accepted);
        if (!synced_ || anchor_ != cycle.position || cycle.emitted.empty()) {
            synced_ = false;
            return;
        }
        const auto end = cycle.position + cycle.emitted.size();
        try {
            if (!ops_.commit_through(end)) {
                stats_.closed = ops_.closed();
                synced_ = false;
                return;
            }
            ops_.accept(cycle.emitted);
            anchor_ = end;
        } catch (const std::exception& error) {
            stats_.failed = true;
            stats_.closed = error.what();
            synced_ = false;
        } catch (...) {
            stats_.failed = true;
            stats_.closed = "the drafter failed";
            synced_ = false;
        }
    }

    void abandoned() noexcept override {
        drafted_ = false;
        synced_ = false;
    }

    [[nodiscard]] const BlockProposalStats& stats() const noexcept { return stats_; }
    [[nodiscard]] Ops& ops() noexcept { return ops_; }

private:
    // The optional operations. A failure of one never reaches the target's cycle: it stops this source.
    void report_ids(const spec::BlockCycle& cycle) noexcept {
        if constexpr (requires(Ops& ops) { ops.committed_ids(cycle.position, cycle.emitted); }) {
            if (stats_.failed || cycle.emitted.empty()) return;
            try {
                ops_.committed_ids(cycle.position, cycle.emitted);
            } catch (...) {
                stats_.failed = true;
                stats_.closed = "the drafter failed";
                synced_ = false;
            }
        }
    }
    void report_round(const spec::BlockCycle& cycle) noexcept {
        if constexpr (requires(Ops& ops) { ops.round(cycle, 0.0); }) {
            if (stats_.failed) return;
            try {
                ops_.round(cycle, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                           proposed_at_).count());
            } catch (...) {
                stats_.failed = true;
                stats_.closed = "the drafter failed";
                synced_ = false;
            }
        }
    }
    void decline(const std::string& reason) {
        ++stats_.declined;
        if (!reason.empty()) stats_.closed = reason;
        synced_ = synced_ && reason.empty();
    }
    void fail(const char* reason, spec::BlockProposal& out) {
        out.clear();
        stats_.failed = true;
        stats_.closed = reason;
        synced_ = false;
        ++stats_.declined;
    }

    Ops ops_;
    RowAcceptance rows_;
    BlockProposalStats stats_;
    bool synced_ = false, drafted_ = false;
    std::uint64_t anchor_ = 0U;
    std::uint32_t drafted_rows_ = 0U;
    std::chrono::steady_clock::time_point proposed_at_{};
};

}  // namespace strix::spec::dflash

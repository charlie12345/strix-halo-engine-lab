#pragma once
// The resident block drafter (spec::dflash::Resident) over a post-mix tap target
// (src/spec/dflash/post_mix_target.hpp), behind a host interface: an entry point that owns a target whose tap point
// is one of the shared TargetTapPoint rows (PostMixDrafterBinding::tap_point, stream 0 of the post-mix rows unless
// declared otherwise) and whose embedding and head are resident GGML Q8_0 matrices binds the drafter without
// compiling a device kernel. The kernels are the shared drafter's, instantiated once in
// src/spec/dflash/post_mix_drafter.hip. HIP only.
//
// Lifecycle of one sequence, all on the caller's thread:
//   capture(layer, rows, element_bytes, position, stream)   for each tapped layer of a computed position
//   commit(position)                                         the target committed the position
//   observe(token, position)                                 before the target computes `token` at `position`
// observe() runs the speculative loop of a fixed draft depth against the tokens the target itself commits
// (PostMixShadow below): the drafter proposes from an anchor, the following inputs of the target are compared with
// the proposal, and the round closes at the first difference. The target is never changed by a draft, so the ids of
// a run with the drafter equal the ids of a run without it; the record is the accepted length per round.
//
// A plane that cannot serve a draft (a position without its taps, a value that does not store finite, the capacity)
// closes with a reason and no draft is produced from it.
//
// Speculation (block_proposer()): the same drafter as the external proposal source of a greedy verify window
// (spec::BlockProposer through spec::dflash::BlockProposalController, strix/spec/dflash/block_proposal.hpp). The
// target computes rows ahead of its frontier (a verify window of 1 + candidates rows); capture() stores them and the
// proposer commits the plane by the target's frontier at each cycle, so the taps of the accepted tail are the ones the
// next proposal reads. A drafter serves one of the two arms: observe() or block_proposer(), never both.
// Home: shared (strix::spec::dflash).
#include "strix/engine_profile.hpp"
#include "strix/spec/dflash/block_proposal.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/packed_projector.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"
#include "strix/spec/target_tap.hpp"
#include "strix/spec/verify/block_proposer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strix::spec::dflash {

struct PostMixDrafterBinding {
    std::filesystem::path directory;       // config.json + model.safetensors of the drafter
    profile::Name tier = profile::Name::standard;
    std::uint32_t hidden = 0U, streams = 0U, target_layers = 0U, vocab = 0U;
    std::uint32_t max_positions = 0U;      // capacity of the committed tap plane
    // Which H-wide row of a tapped layer the drafter was trained on (strix/spec/target_tap.hpp): stream 0 of the
    // post-mix rows, their mean over the streams, or the next layer's collapsed block input.
    spec::TargetTapPoint tap_point = spec::TargetTapPoint::post_mix_stream0;
    // The target's own tables on the device, GGML Q8_0 [rows][hidden] (34 bytes per 32 values).
    const std::uint8_t* embed_q8 = nullptr;
    std::uint32_t embed_rows = 0U;
    const std::uint8_t* head_q8 = nullptr;
    void* stream = nullptr;                // the drafter's device stream (nullptr: the default stream)
    // Shortlist head policy of the model (STRIX_DFLASH_SHORTLIST_HEAD). Unset: the switch is refused by name.
    shortlist::Geometry shortlist{};
    shortlist::PressureConfig pressure{};
    // Optional images of the drafter's projection matrices (packed_projector.hpp), owned by the caller and alive for
    // the drafter's lifetime. nullptr: the drafter uploads and runs its BF16 matrices.
    PackedProjector* projector = nullptr;
};

// Accepted length per round of the fixed-depth loop: tokens per round = accepted + 1.
struct PostMixShadowStats {
    std::uint64_t rounds = 0U, proposed = 0U, accepted = 0U;
    std::vector<std::uint64_t> accepted_histogram;  // [accepted length] -> rounds, 0 .. depth
    double draft_ms = 0.0;                           // wall of the draft calls (enqueue + id read)
    std::string closed;                              // empty: the plane served every round

    [[nodiscard]] double tokens_per_round() const noexcept {
        return rounds == 0U ? 0.0 : 1.0 + static_cast<double>(accepted) / static_cast<double>(rounds);
    }
    [[nodiscard]] std::string json() const {
        std::string out = "{\"rounds\":" + std::to_string(rounds) + ",\"proposed\":" + std::to_string(proposed) +
            ",\"accepted\":" + std::to_string(accepted) + ",\"accepted_histogram\":[";
        for (std::size_t i = 0U; i < accepted_histogram.size(); ++i)
            out += (i ? "," : "") + std::to_string(accepted_histogram[i]);
        char number[64];
        std::snprintf(number, sizeof number, "%.4f", tokens_per_round());
        out += std::string("],\"tokens_per_round\":") + number;
        std::snprintf(number, sizeof number, "%.3f", rounds == 0U ? 0.0 : draft_ms / static_cast<double>(rounds));
        out += std::string(",\"draft_ms_per_round\":") + number + ",\"closed\":\"" + closed + "\"}";
        return out;
    }
};

// The round bookkeeping of observe(), separate from the device so a host test states it: `propose(anchor, position,
// depth)` returns the proposal for positions position + 1 .. position + depth and `accept(emitted)` receives the
// accepted ids plus the id that closed the round (ChainDrafter::accept).
class PostMixShadow {
public:
    explicit PostMixShadow(std::uint32_t depth) : depth_(depth) { stats_.accepted_histogram.assign(depth + 1U, 0U); }

    // `token` is the id the target is about to compute at `position`; positions below it are committed.
    // A position that does not follow the previous one (a rewound or restarted sequence) drops the open round
    // without a record; restarted() then holds until the next proposal has been made (it is true inside propose).
    template <class Propose, class Accept>
    void observe(std::uint32_t token, std::uint64_t position, bool draft_here, Propose&& propose, Accept&& accept) {
        if (seen_ && position != next_) {
            open_ = false;
            restarted_ = true;  // until the next proposal: its anchor starts the drafter's sequence again
        }
        seen_ = true;
        next_ = position + 1U;
        if (open_) {
            const auto index = static_cast<std::size_t>(position - base_ - 1U);
            emitted_.push_back(token);
            // Accepted so far: the round closes on the first id that differs or that follows the last proposal.
            if (index < proposal_.size() && proposal_[index] == token) return;
            const auto length = emitted_.size() - 1U;
            ++stats_.rounds;
            stats_.proposed += proposal_.size();
            stats_.accepted += length;
            ++stats_.accepted_histogram[std::min<std::size_t>(length, depth_)];
            accept(std::span<const std::uint32_t>(emitted_));
            open_ = false;
        }
        if (!draft_here) return;
        proposal_.clear();
        propose(token, position, depth_, proposal_);
        restarted_ = false;
        if (proposal_.size() > depth_) proposal_.resize(depth_);
        emitted_.clear();
        base_ = position;
        open_ = !proposal_.empty();
    }

    [[nodiscard]] bool open() const noexcept { return open_; }
    [[nodiscard]] bool restarted() const noexcept { return restarted_; }
    [[nodiscard]] std::uint32_t depth() const noexcept { return depth_; }
    [[nodiscard]] PostMixShadowStats& stats() noexcept { return stats_; }
    [[nodiscard]] const PostMixShadowStats& stats() const noexcept { return stats_; }

private:
    std::uint32_t depth_;
    bool open_ = false, restarted_ = false, seen_ = false;
    std::uint64_t base_ = 0U, next_ = 0U;
    std::vector<std::uint32_t> proposal_, emitted_;
    PostMixShadowStats stats_;
};

class PostMixDrafter {
public:
    // Throws when the drafter's config does not bind to the target (width, vocabulary, a capture id outside the
    // target's layers, a geometry outside the resident plan) or its weights do not load.
    explicit PostMixDrafter(const PostMixDrafterBinding& binding);
    ~PostMixDrafter();
    PostMixDrafter(const PostMixDrafter&) = delete;
    PostMixDrafter& operator=(const PostMixDrafter&) = delete;

    [[nodiscard]] const Config& config() const noexcept;
    [[nodiscard]] bool taps(std::uint32_t layer) const noexcept;
    [[nodiscard]] spec::TargetTapPoint tap_point() const noexcept;
    // The tap row of `layer` at `position` from its source row, enqueued on `producer` (the stream that wrote the
    // row; nullptr: the default stream): the post-mix row [streams][hidden] of `layer` for the post-mix points, the
    // block input row [hidden] of layer + 1 for block_input. element_bytes: 2 = BF16, 4 = FP32.
    void capture(std::uint32_t layer, const void* mixed, unsigned element_bytes, std::uint64_t position, void* producer);
    void commit(std::uint64_t position);
    // Before the target computes `token` at `position` (generated = the id was chosen by the target, not supplied).
    void observe(std::uint32_t token, std::uint64_t position, bool generated);
    [[nodiscard]] const PostMixShadowStats& stats() const noexcept;
    // The speculation arm: the proposer a verify-window owner binds (the same object on every call). Its first call
    // fixes the arm; observe() then throws, as block_proposer() does after observe().
    [[nodiscard]] std::shared_ptr<spec::BlockProposer> block_proposer();
    // Rounds of the speculation arm (empty record before block_proposer()).
    [[nodiscard]] BlockProposalStats block_stats() const;

private:
    struct Impl;
    friend struct SpeculationOps;  // the speculation arm's drafter operations (post_mix_drafter.hip)
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::spec::dflash

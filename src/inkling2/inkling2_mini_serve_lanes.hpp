#pragma once

#include "inkling2_mini_resident_decoder.hpp"
#include "inkling2_mini_resident_dflash.hpp"
#include "inkling2_mini_resident_dspark.hpp"
#include "inkling2_mini_drafters.hpp"
#include "inkling2_mini_verify_cost.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::inkling2 {

// The served lone-lane speculation of an Inkling 2 Mini cohort, HIP or CUDA (serve::FixedKvLaneBinding): the command
// line's drafters (the resolver of inkling2_mini_drafters.hpp: the MTP sidecar DSpark and the block-diffusion drafter
// DFlash 2) over the served decoder's slot 0 tap plane. Both bound: both are offered as arms of the shared per-regime
// selector alongside lookup, in the order resolved by the command line's mini_draft_arms. Slot 0's taps are
// its only tap plane: a lane on another slot, or slot 0 after one
// of its rows ran inside a grouped forward or a cohort program (no tap store), drafts lookup-only (the shared
// LaneSpeculator asks ready() first). The drafters live with the server; each new slot-0 sequence restarts their
// projected context.
class MiniServeLaneBinding final : public serve::FixedKvLaneBinding {
public:
    // dspark / dflash: the resolved sidecar file / block drafter directory (empty: not bound; at least one is set).
    MiniServeLaneBinding(MiniResidentDecoder& decoder, unsigned positions, const std::string& dspark,
                         const std::string& dflash, bool block_wins_ties, profile::Name tier = profile::Name::standard)
        : decoder_(decoder), block_wins_ties_(block_wins_ties) {
        if (!dspark.empty()) dspark_.emplace(decoder, positions, dspark);
        if (!dflash.empty()) dflash_.emplace(MiniDFlashTarget{decoder}, dflash, tier);
        if (!dspark_ && !dflash_) throw std::invalid_argument("served lane binding: no drafter");
    }

    // Every healthy model drafter is offered alongside the lookup arm.
    [[nodiscard]] std::vector<spec::ChainArm> chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                         std::uint64_t position) override {
        if (!restart(lane, position)) return {};
        auto* sidecar = dspark_ && !dspark_->failed() ? &*dspark_ : nullptr;
        auto* block = dflash_ && !dflash_->failed() ? &*dflash_ : nullptr;
        if (sidecar) sidecar->start(anchor, static_cast<std::uint32_t>(position));
        if (block) block->start(anchor, static_cast<std::uint32_t>(position));
        return mini_draft_arms(sidecar, block, block_wins_ties_, kMiniBuildBackend == "hip");
    }
    // One drafter (the command line's chain_drafter: the block drafter when bound, else the sidecar).
    [[nodiscard]] spec::ChainDrafter* chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                    std::uint64_t position) override {
        if (!restart(lane, position)) return nullptr;
        if (dflash_ && !dflash_->failed()) {
            dflash_->start(anchor, static_cast<std::uint32_t>(position));
            return &*dflash_;
        }
        if (!dspark_ || dspark_->failed()) return nullptr;
        dspark_->start(anchor, static_cast<std::uint32_t>(position));
        return &*dspark_;
    }
    void seed(spec::BlockDrafter& drafter) const override {
        drafter.seed_verify_shape(mini_verify_shape(decoder_.max_verify_rows()));
    }
    [[nodiscard]] bool ready(std::uint32_t lane) const override {
        return lane == 0U && decoder_.slot0_taps_complete();
    }
    [[nodiscard]] bool round_drafts() const override {
        return decoder_.cohort_draft_tap_rows() != 0U && dspark_ && !dspark_->failed() && !round_declined_;
    }

    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        for (auto& offer : round_proposals_) {
            offer.ids.clear();
            offer.probability.clear();
        }
        if (!round_drafts()) return;
        for (const auto& lane : lanes) {
            if (lane.output != serve::CohortOutput::greedy ||
                !decoder_.cohort_draft_ready(lane.lane, lane.position)) continue;
            if (round_proposals_.size() <= lane.lane) round_proposals_.resize(std::size_t{lane.lane} + 1U);
            auto& offer = round_proposals_[lane.lane];
            auto& ids = offer.ids;
            try {
                if (dspark_->start_slot(lane.lane, lane.pending, static_cast<std::uint32_t>(lane.position))) {
                    dspark_->draft({}, lane.room, ids);
                    if (price_round_drafts_ && !ids.empty()) {
                        const auto confidence = dspark_->last_confidence();
                        const auto usable = confidence.first(std::min(confidence.size(), ids.size()));
                        offer.probability.assign(usable.begin(), usable.end());
                    }
                }
                if (!ids.empty() && lane.lane != 0U && !reported_round_drafts_) {
                    reported_round_drafts_ = true;
                    std::fprintf(stderr, "Inkling %s mixed DSpark slot=%u position=%llu offered=%zu\n",
                                 kMiniBuildBackend == "hip" ? "HIP" : "CUDA", lane.lane,
                                 static_cast<unsigned long long>(lane.position), ids.size());
                }
            } catch (const std::runtime_error& error) {
                round_declined_ = true;
                std::fprintf(stderr, "Inkling mixed DSpark stopped: %s\n", error.what());
                break;
            }
        }
    }

    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& ids,
                 std::vector<double>& probability) override {
        ids.clear();
        probability.clear();
        if (lane >= round_proposals_.size()) return;
        const auto& offered = round_proposals_[lane];
        const auto take = std::min<std::size_t>(room, offered.ids.size());
        ids.assign(offered.ids.begin(), offered.ids.begin() + static_cast<std::ptrdiff_t>(take));
        const auto priced = std::min(take, offered.probability.size());
        probability.assign(offered.probability.begin(), offered.probability.begin() + static_cast<std::ptrdiff_t>(priced));
    }

    [[nodiscard]] const char* drafters_name() const noexcept {
        return dspark_ && dflash_ ? "dspark+dflash2 (selector)" : dflash_ ? "dflash2" : "dspark";
    }

private:
    // The drafters' context follows slot 0's sequence; false when the lane cannot draft from the model.
    bool restart(std::uint32_t lane, std::uint64_t position) {
        if (!ready(lane) || position > std::numeric_limits<std::uint32_t>::max())
            return false;
        if (decoder_.slot0_sequence() != sequence_) {
            if (dflash_) dflash_->restart_sequence();
            sequence_ = decoder_.slot0_sequence();
        }
        return true;
    }

    MiniResidentDecoder& decoder_;
    std::optional<MiniResidentDSpark> dspark_;
    std::optional<MiniResidentDFlash> dflash_;
    struct RoundOffer {
        std::vector<std::uint32_t> ids;
        std::vector<double> probability;
    };
    std::vector<RoundOffer> round_proposals_;
    const bool price_round_drafts_ = serve::mixed_row_cost_enabled();
    bool block_wins_ties_;
    bool round_declined_ = false;
    bool reported_round_drafts_ = false;
    std::uint64_t sequence_ = 0;  // the slot-0 sequence the drafters' context was projected for (0: none yet)
};

} // namespace strix::inkling2

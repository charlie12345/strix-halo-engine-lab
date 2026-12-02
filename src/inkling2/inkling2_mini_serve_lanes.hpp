#pragma once

#include "inkling2_mini_resident_model.hpp"
#include "inkling2_mini_draft_model.hpp"
#include "inkling2_mini_drafters.hpp"
#include "inkling2_mini_verify_cost.hpp"
#include "spec/verify/resident_block_pass.hpp"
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

// The single-lane selector uses the slot-0 resident drafters. The
// multi-lane round reads the committed tap plane and sequence of each slot.
class MiniServeLaneBinding final : public serve::FixedKvLaneBinding, private serve::SpeculativeRoundDraft {
public:
    // dspark / dflash: the resolved sidecar file / block drafter directory (empty: not bound; at least one is set).
    MiniServeLaneBinding(MiniResidentDecoder& decoder, unsigned positions, const std::string& dspark,
                         const std::string& dflash, bool block_wins_ties, profile::Name tier, unsigned lane_slots,
                         bool mixed_dspark, bool mixed_dflash, bool served_block)
        : decoder_(decoder), block_offer_by_slot_(mixed_dflash ? lane_slots : 0U, kNoOffer),
          price_round_drafts_(serve::cohort_schedule_calibration_enabled(tier == profile::Name::standard) &&
                              serve::mixed_row_cost_enabled()),
          block_wins_ties_(block_wins_ties), mixed_dspark_(mixed_dspark), mixed_dflash_(mixed_dflash),
          tier_(tier), served_block_(served_block) {
        if (!dspark.empty()) dspark_.emplace(decoder, positions, dspark, mixed_dspark ? lane_slots : 1U);
        if (!dflash.empty())
            dflash_.emplace(MiniDFlashTarget{decoder}, dflash, tier, spec::dflash::BlockSplitQualification{},
                            mixed_dflash ? lane_slots : 1U);
        if (!dspark_ && !dflash_) throw std::invalid_argument("served lane binding: no drafter");
        const bool block_round = mixed_dflash_ && dflash_ && dflash_->batches_lane_drafts();
        if ((block_round && !mixed_dspark_) ||
            (serve::resident_round_inputs_enabled() && (block_round || (mixed_dspark_ && dspark_))))
            decoder_.bind_speculative_round(this);
    }

    ~MiniServeLaneBinding() override {
        decoder_.bind_speculative_round(nullptr);
        if (dflash_ && dflash_->round_reused_drafts() != 0U)
            std::fprintf(stderr, "Inkling speculative round reused_drafts=%llu\n",
                         static_cast<unsigned long long>(dflash_->round_reused_drafts()));
        resident_owner_.report(dflash_ && !dflash_->failed() ? "dflash" : "dspark");
    }

    // Every healthy model drafter is offered alongside the lookup arm.
    [[nodiscard]] std::vector<spec::ChainArm> chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                         std::uint64_t position) override {
        resident_owner_.discard_lookahead();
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
        resident_owner_.discard_lookahead();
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
    [[nodiscard]] std::uint64_t round_bytes_per_slot(unsigned tap_rows) const {
        return (mixed_dflash_ && dflash_ ? dflash_->lane_context_bytes() : 0U) +
               (mixed_dspark_ && dspark_ ? mini_dspark_context_bytes(tap_rows) : 0U);
    }

    [[nodiscard]] bool resident_draft_available(bool sampled) const override {
        return (!sampled || mini_resident_sampling_tier(tier_)) && exec::resident_draft_verify_requested(sampled || served_block_);
    }

    [[nodiscard]] exec::ResidentDraftVerifyOutput resident_draft_step(std::uint32_t lane, std::uint32_t anchor,
        std::uint64_t position, std::uint32_t room, std::span<const std::uint32_t> stops, TokenSampler* sampler) override {
        if (!spec::resident_block_pass_requested(sampler, mini_resident_sampling_tier(tier_), served_block_) ||
            !decoder_.admits_resident_draft_verify() || !restart(lane, position)) return {};
        const auto first = static_cast<std::uint32_t>(position);
        if (dflash_ && !dflash_->failed())
            return resident_owner_.step(decoder_, *dflash_, anchor, first, room, stops, sampler, served_block_);
        if (dspark_ && !dspark_->failed())
            return resident_owner_.step(decoder_, *dspark_, anchor, first, room, stops, sampler);
        return {};
    }

    [[nodiscard]] bool round_drafts() const override {
        return decoder_.cohort_draft_tap_rows() != 0U &&
               ((mixed_dflash_ && dflash_ && !block_declined_) || (mixed_dspark_ && dspark_ && !dspark_->failed()));
    }

    bool reserve_resident_round(std::span<serve::CohortProposal> lanes) override {
        resident_sidecar_ = false;
        if (block_reply_pending_) return false;
        const bool sampled = std::ranges::any_of(lanes, [](const auto& lane) { return lane.sampler != nullptr; });
        if (mixed_dflash_ && dflash_ && !block_declined_ && reserve_block_inputs(lanes, sampled)) return true;
        if (sampled) return false;
        resident_sidecar_ = mixed_dspark_ && dspark_ && dspark_->reserve_round_inputs(lanes);
        return resident_sidecar_;
    }

private:
    bool reserve_block_inputs(std::span<serve::CohortProposal> lanes, bool sampled) {
        block_lanes_.clear();
        const MiniDFlashTarget target{decoder_};
        for (const auto& lane : lanes) {
            if (!decoder_.cohort_draft_ready(lane.lane, lane.position) ||
                (lane.output != serve::CohortOutput::greedy && (!lane.sampler || !dflash_->samples_lane_draft(*lane.sampler))))
                return false;
            const auto position = static_cast<unsigned>(lane.position);
            block_lanes_.push_back({lane.lane, position, lane.pending, std::min(lane.room, dflash_->max_drafts()),
                                    target.lane_sequence(lane.lane), target.lane_taps(lane.lane, position), lane.sampler});
        }
        if (sampled ? !dflash_->reserve_sampled_round_inputs(block_lanes_) : !dflash_->reserve_round_inputs(block_lanes_))
            return false;
        for (std::size_t i = 0; i < lanes.size(); ++i) lanes[i].room = block_lanes_[i].count;
        return true;
    }

public:
    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        resident_sidecar_ = false;
        resident_owner_.discard_lookahead();
        finish_block_round();
        for (auto& offer : sidecar_proposals_) {
            offer.ids.clear();
            offer.probability.clear();
        }
        std::ranges::fill(block_offer_by_slot_, kNoOffer);
        if (!round_drafts()) return;

        if (mixed_dflash_ && dflash_ && !block_declined_) {
            block_lanes_.clear();
            const MiniDFlashTarget target{decoder_};
            for (const auto& lane : lanes) {
                if ((lane.output != serve::CohortOutput::greedy && !decoder_.samples_windows_in_round()) ||
                    lane.room == 0U ||
                    !decoder_.cohort_draft_ready(lane.lane, lane.position)) continue;
                const auto position = static_cast<unsigned>(lane.position);
                const auto* sampler = lane.sampler && dflash_->samples_lane_draft(*lane.sampler) ? lane.sampler : nullptr;
                block_lanes_.push_back({lane.lane, position, lane.pending, std::min(lane.room, dflash_->max_drafts()),
                    target.lane_sequence(lane.lane), target.lane_taps(lane.lane, position), sampler});
            }
            block_proposals_.resize(block_lanes_.size());
            try {
                const bool sidecar = mixed_dspark_ && dspark_ && !dspark_->failed();
                if (!sidecar && !block_lanes_.empty() && dflash_->batches_lane_drafts()) {
                    if (dflash_->reuse_round_drafts(block_lanes_, block_proposals_)) {
                        publish_block_offers();
                        return;
                    }
                    (void)dflash_->enqueue_lane_drafts(block_lanes_);
                    block_reply_pending_ = true;
                    return;
                }
                dflash_->draft_lanes(block_lanes_, block_proposals_);
                publish_block_offers();
            } catch (const std::runtime_error& error) {
                decline_block_round(error);
            }
        }

        if (!mixed_dspark_ || !dspark_ || dspark_->failed()) return;
        sidecar_lanes_.clear();
        for (const auto& lane : lanes)
            if (block_offer(lane.lane) == nullptr) sidecar_lanes_.push_back(lane);
        if (sidecar_lanes_.empty()) return;
        try {
            dspark_->draft_slots(sidecar_lanes_, sidecar_proposals_, price_round_drafts_);
            if (!reported_sidecar_round_) {
                for (const auto& lane : sidecar_lanes_) {
                    if (lane.lane == 0U || lane.lane >= sidecar_proposals_.size() ||
                        sidecar_proposals_[lane.lane].ids.empty()) continue;
                    reported_sidecar_round_ = true;
                    std::fprintf(stderr, "Inkling %s mixed DSpark slot=%u position=%llu offered=%zu block_batch=%u\n",
                                 kMiniBuildBackend.data(), lane.lane, static_cast<unsigned long long>(lane.position),
                                 sidecar_proposals_[lane.lane].ids.size(), dspark_->batch_lanes());
                    break;
                }
            }
        } catch (const std::runtime_error& error) {
            std::fprintf(stderr, "Inkling mixed DSpark stopped: %s\n", error.what());
        }
    }

    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& ids,
                 std::vector<double>& probability) override {
        finish_block_round();
        ids.clear();
        probability.clear();
        if (const auto* offer = block_offer(lane)) {
            copy_offer(*offer, room, ids, probability);
        } else if (lane < sidecar_proposals_.size()) {
            copy_offer(sidecar_proposals_[lane], room, ids, probability);
        }
    }

    [[nodiscard]] const char* drafters_name() const noexcept {
        return dspark_ && dflash_ ? "dspark+dflash2 (selector)" : dflash_ ? "dflash2" : "dspark";
    }

private:
    std::uint64_t prepare(std::span<const ::strix::session::SlotRows> windows,
                          std::span<const std::uint32_t> ids, bool resident) override {
        if (resident && resident_sidecar_) {
            dspark_->enqueue_resident_round();
            return std::uint64_t{1} << 63U;  // DSpark binds no next-draft graph tail.
        }
        if (!dflash_ || block_declined_ || block_reply_pending_ || (!resident && mixed_dspark_)) return 0U;
        return dflash_->prepare_round_lookahead(windows, ids, decoder_.cohort_draft_tap_rows(), resident);
    }

    [[nodiscard]] serve::ResidentRoundInputs resident_inputs() const override {
        return resident_sidecar_ ? dspark_->resident_round_inputs() : dflash_->resident_round_inputs();
    }
    [[nodiscard]] serve::ResidentRoundInputs enqueue_sampled_inputs() override {
        return dflash_->enqueue_sampled_round_inputs();
    }
    void finish_sampled_inputs(std::span<const ::strix::session::SlotRows> windows,
                               std::span<const std::uint32_t> usable) noexcept override {
        dflash_->finish_sampled_round_inputs(windows, usable);
    }

    void enqueue(const core::CohortGreedyPrefix& prefix, const core::ResidentGreedy& greedy, bool resident) override {
        if (!resident || !resident_sidecar_) dflash_->enqueue_round_lookahead(prefix, greedy, resident);
    }
    void enqueue_draft(bool capturing, bool resident) override {
        if (!resident || !resident_sidecar_) dflash_->enqueue_round_drafts(capturing, resident);
    }
    void submitted(bool resident) noexcept override {
        if (!resident || !resident_sidecar_) dflash_->round_drafts_submitted(resident);
    }
    void finish_resident_inputs(std::span<const ::strix::session::SlotRows> windows,
                                std::span<const std::uint32_t> usable, bool consumed) override {
        if (resident_sidecar_) dspark_->finish_resident_round_inputs(windows, usable, consumed);
        else dflash_->finish_resident_round_inputs(windows, usable);
        resident_sidecar_ = false;
    }

    void finish_block_round() {
        if (!block_reply_pending_) return;
        block_reply_pending_ = false;
        try {
            dflash_->finish_lane_drafts(block_proposals_);
            publish_block_offers();
        } catch (const std::runtime_error& error) {
            decline_block_round(error);
        }
    }

    void publish_block_offers() {
        for (std::size_t i = 0; i < block_lanes_.size(); ++i)
            block_offer_by_slot_.at(block_lanes_[i].slot) = i;
        if (!reported_block_round_ && block_lanes_.size() > 1U) {
            reported_block_round_ = true;
            const auto sampled = std::ranges::count_if(block_lanes_, [](const auto& job) { return job.sampler != nullptr; });
            std::fprintf(stderr, "Inkling %s mixed DFlash2 lanes=%zu block_batch=%u sampled=%zu\n",
                         kMiniBuildBackend.data(), block_lanes_.size(), dflash_->batch_lanes(),
                         static_cast<std::size_t>(sampled));
        }
    }

    void decline_block_round(const std::runtime_error& error) {
        block_declined_ = true;
        block_lanes_.clear();
        block_proposals_.clear();
        std::fprintf(stderr, "Inkling mixed DFlash2 stopped: %s\n", error.what());
    }

    [[nodiscard]] const MiniResidentDFlash::LaneOffer* block_offer(unsigned lane) const {
        if (lane >= block_offer_by_slot_.size()) return nullptr;
        const auto index = block_offer_by_slot_[lane];
        return index == kNoOffer || block_proposals_[index].ids.empty() ? nullptr : &block_proposals_[index];
    }

    static void copy_offer(const spec::LaneDraftOffer& offer, std::uint32_t room, std::vector<std::uint32_t>& ids,
                           std::vector<double>& probability) {
        const auto take = std::min<std::size_t>(room, offer.ids.size());
        ids.assign(offer.ids.begin(), offer.ids.begin() + static_cast<std::ptrdiff_t>(take));
        const auto priced = std::min(take, offer.probability.size());
        probability.assign(offer.probability.begin(), offer.probability.begin() + static_cast<std::ptrdiff_t>(priced));
    }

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
    std::vector<MiniResidentDSpark::RoundOffer> sidecar_proposals_;
    std::vector<MiniResidentDFlash::LaneOffer> block_proposals_;
    std::vector<MiniResidentDFlash::LaneRequest> block_lanes_;
    static constexpr auto kNoOffer = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> block_offer_by_slot_;
    std::vector<serve::CohortProposal> sidecar_lanes_;
    const bool price_round_drafts_;
    bool block_wins_ties_;
    bool mixed_dspark_;
    bool mixed_dflash_;
    profile::Name tier_;
    bool served_block_;
    spec::ResidentBlockOwner resident_owner_;
    bool resident_sidecar_ = false;
    bool block_reply_pending_ = false;
    bool block_declined_ = false;
    bool reported_block_round_ = false;
    bool reported_sidecar_round_ = false;
    std::uint64_t sequence_ = 0;  // the slot-0 sequence the drafters' context was projected for (0: none yet)
};

} // namespace strix::inkling2

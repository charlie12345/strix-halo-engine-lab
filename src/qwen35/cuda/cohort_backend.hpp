#pragma once
// qwen35 CUDA binding of the shared multi-request decoder (strix/serve/cohort_decode.hpp).
// Home: shared scheduling (serve::CohortDecoder) and shared per-lane MTP drafts (serve::SlotMtpDrafts); this file is
// only the family adapter onto the engine's slot API.
// CudaEngine::forward_slots computes every row bitwise as the slot alone (cuda_engine.hpp, "Multi-session"), which is
// the backend invariant the decoder needs: each request's ids equal its solo greedy run whatever shares the forward.
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/cuda_spec.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>
namespace strix::qwen35 {
class CudaCohortBackend final : public serve::CohortBackend {
    using Drafts = serve::SlotMtpDrafts<CudaEngine, CudaChainDev>;

public:
    static constexpr std::uint32_t kRowsPerForward = 32;  // forward_slots: total rows over all groups <= 32
    CudaCohortBackend(CudaEngine& engine, std::uint32_t lanes)
        : e_(engine), lanes_(lanes),
          drafts_(engine, lanes, Drafts::Declared{kRowsPerForward, model_data::qwen3_8_27b::drafter::arms}) {
        if (lanes == 0) throw std::invalid_argument("cohort backend: lanes >= 1");
        e_.configure_slots(lanes, true);
    }
    void set_drafting(bool enabled) { drafts_.set_drafting(enabled); }
    // Round drafting (default on; false = each lane drafts on its own, the rollback).
    void set_round_drafts(bool on) { drafts_.set_round_drafts(on); }
    [[nodiscard]] std::uint32_t lanes() const override { return lanes_; }
    [[nodiscard]] std::uint32_t rows_per_forward() const override { return kRowsPerForward; }
    [[nodiscard]] std::uint32_t max_positions() const override { return e_.options().max_positions; }
    [[nodiscard]] serve::PrefillGroupCapacity prompt_group_capacity() const override {
        return {.members = std::min(lanes_, kRowsPerForward), .rows = kRowsPerForward, .member_rows = kRowsPerForward};
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        if (tokens.empty() && first) e_.reset_slot(lane);
        for (std::size_t off = 0; off < tokens.size(); off += kRowsPerForward) {
            const serve::CohortPrompt member{lane, tokens.subspan(off, std::min<std::size_t>(kRowsPerForward, tokens.size() - off)),
                                             first && off == 0};
            prefill_group({&member, 1U});
        }
    }
    void prefill_group(std::span<const serve::CohortPrompt> members) override {
        if (members.empty() || members.size() > std::min(lanes_, kRowsPerForward))
            throw std::invalid_argument("CUDA Qwen cohort: invalid prompt group size");
        slots_.clear();
        prompt_ids_.clear();
        for (const auto& member : members) {
            if (member.lane >= lanes_ || member.tokens.empty() || member.tokens.size() > kRowsPerForward - prompt_ids_.size() ||
                std::ranges::any_of(slots_, [&](const auto& slot) { return slot.slot == member.lane; }))
                throw std::invalid_argument("CUDA Qwen cohort: invalid prompt group member");
            slots_.push_back({member.lane, static_cast<std::uint32_t>(member.tokens.size())});
            prompt_ids_.insert(prompt_ids_.end(), member.tokens.begin(), member.tokens.end());
        }
        for (const auto& member : members)
            if (member.first) e_.reset_slot(member.lane);
        const auto out = e_.forward_slots(slots_.data(), static_cast<std::uint32_t>(slots_.size()), prompt_ids_.data(),
                                          LogitRows::none, true);
        std::size_t row = 0;
        for (const auto& member : members) {
            drafts_.prompt(member.lane, member.first, drafts_.at(out, row), member.tokens);
            row += member.tokens.size();
        }
    }
    void verify(std::span<const serve::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        slots_.resize(groups.size());
        staged_.resize(groups.size());
        std::uint32_t row = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            slots_[i] = {groups[i].lane, groups[i].rows};
            staged_[i] = {groups[i].lane, row, groups[i].rows};
            row += groups[i].rows;
        }
        pending_ = e_.forward_slots(slots_.data(), static_cast<std::uint32_t>(slots_.size()), tokens.data(),
                                    LogitRows::all, false);
        e_.read_top(pending_, static_cast<std::uint32_t>(top.size()), top.data());
        drafts_.stage(pending_, staged_, tokens, top);
    }
    [[nodiscard]] bool supports_final_logits() const override { return true; }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        std::uint32_t row_end = 0;
        for (const auto& slot : slots_) {
            row_end += slot.rows;
            if (slot.slot != lane) continue;
            logits_.resize(e_.config().vocab);
            e_.read_logits(pending_, row_end - 1U, logits_.data());
            return logits_;
        }
        throw std::logic_error("cohort backend: final logits requested for a lane outside the window");
    }
    void commit(std::span<const std::uint32_t> accept) override {
        e_.commit_slots(accept.data());
        drafts_.commit(accept);
    }
    [[nodiscard]] bool device_drafts() const override { return drafts_.on(); }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        drafts_.propose(lane, room, tokens, probability);
    }
    [[nodiscard]] bool proposes_in_round() const override { return true; }
    void propose_round(std::span<const serve::CohortProposal> lanes) override { drafts_.propose_round(lanes); }
    [[nodiscard]] spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                        std::uint64_t) override {
        return drafts_.lane_chain_drafter(lane, anchor);
    }
    [[nodiscard]] std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                             std::uint64_t) override {
        return drafts_.lane_chain_arms(lane, anchor);
    }
    void release(std::uint32_t) override {}  // the slot is reset by the next request's first prefill
private:
    CudaEngine& e_;
    std::uint32_t lanes_;
    std::vector<SlotRows> slots_;
    std::vector<std::uint32_t> prompt_ids_;
    std::vector<Drafts::Staged> staged_;
    RowsOut pending_{};
    std::vector<float> logits_;
    Drafts drafts_;
};
}  // namespace strix::qwen35

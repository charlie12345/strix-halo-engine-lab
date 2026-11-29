#pragma once

// Qwen Flash (HIP MTP engine) binding of the shared multi-request decoder (strix/serve/cohort_decode.hpp): the HIP twin
// of src/qwen35/cuda/cohort_backend.hpp. Scheduling, admission and acceptance belong to serve::CohortDecoder; this file
// only maps the decoder's lane calls onto the engine's slots (the MtpBatchRunner lane API):
// - prefill: the slot's whole tiled prompt; the first id is the prompt's own last-row prediction (prefill_emits_first).
// - propose_round / propose: the engine's cohort draft phase (hip_mtp_greedy_cohort_draft), one open cycle per lane.
// - verify: HipMtpWindowVerifier::forward_cohort over the owner chunks of strix::cohort_chunk_plan (each lane's rows on
//   the smallest 2/4/8-row prefix owner; padding rows are never read); top = the target selections of the real rows.
// - commit: commit_cohort keeps the decoder's rows, then finish_cycle publishes them to the lane's drafter.
// Every window row is its serial row's arithmetic (the engine's window invariant), so each request's ids equal its
// lone run whatever shares the pass.

#include "hip_mtp_decode_bridge.hpp"
#include "strix/cohort_small_plan.hpp"
#include "strix/hip_mtp_greedy_runtime.hpp"
#include "strix/hip_mtp_window_verifier.hpp"
#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::decode_cli {

class HipMtpCohortBackend final : public serve::CohortBackend {
public:
    static constexpr std::uint32_t kOwnerRows = 8;  // the largest prefix owner: one lane's window at most
    // Draft rows per lane by live lanes (serve::CohortConfig::max_draft_by_live): the engine's cohort cycle caps a
    // session at 8 / 4 / 2 rows for 1 / 2 / >=3 sessions so that a cycle's sessions fill one 8-row prefix owner.
    [[nodiscard]] static std::vector<std::uint32_t> draft_rows_by_live() { return {7U, 3U, 1U}; }

    HipMtpCohortBackend(MtpBatchRunner& runner, std::uint32_t max_positions)
        : runner_(runner), lanes_(static_cast<std::uint32_t>(runner.slots())), max_positions_(max_positions),
          state_(lanes_) {
        if (lanes_ == 0U || max_positions_ < kOwnerRows) throw std::invalid_argument("cohort backend: slots and context");
    }

    [[nodiscard]] std::uint32_t lanes() const override { return lanes_; }
    // One verify call runs every chunk of the step in one stream of steps (execute_mtp_cohort_chunks).
    [[nodiscard]] std::uint32_t rows_per_forward() const override { return kOwnerRows * lanes_; }
    [[nodiscard]] std::uint32_t max_positions() const override { return max_positions_; }
    [[nodiscard]] std::uint32_t max_window(std::uint32_t lane) const override {
        const auto& slot = runner_.lane(lane);
        return slot.window ? std::min<std::uint32_t>(kOwnerRows, slot.window->logical_rows()) : 1U;
    }

    [[nodiscard]] bool prefill_emits_first() const override { return true; }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        const auto held = first ? 0U : state_.at(lane).prompt.size();
        prefill_scoped(lane, tokens, first, held + tokens.size());
    }
    // The tiled prompt reads the whole prompt in one run: slices are collected until the last one.
    void prefill_scoped(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                        std::uint64_t prompt_tokens) override {
        auto& st = state_.at(lane);
        if (first) {
            st.prompt.clear();
            st.open = false;
        }
        st.prompt.insert(st.prompt.end(), tokens.begin(), tokens.end());
        if (st.prompt.size() < prompt_tokens) return;
        if (st.prompt.size() != prompt_tokens) throw std::logic_error("cohort backend: prompt slices exceed the prompt");
        runner_.lane_prompt(lane, st.prompt);
        if (!runner_.lane(lane).greedy) throw std::logic_error("cohort backend: the lane has no greedy MTP runtime");
    }
    [[nodiscard]] std::uint32_t prefill_top(std::uint32_t lane) override {
        return runner_.lane(lane).pending.predicted_token();
    }

    [[nodiscard]] bool device_drafts() const override { return true; }
    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        std::vector<Open> open;
        for (const auto& p : lanes) open.push_back({p.lane, p.room});
        draft(open);
    }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        auto& st = state_.at(lane);
        if (!st.open) {
            const Open one[1] = {{lane, room}};
            draft(one);
        }
        const auto n = std::min<std::size_t>(room, st.drafts.size());
        tokens.assign(st.drafts.begin(), st.drafts.begin() + static_cast<std::ptrdiff_t>(n));
        probability.assign(st.probabilities.begin(),
                           st.probabilities.begin() + static_cast<std::ptrdiff_t>(std::min(n, st.probabilities.size())));
    }

    void verify(std::span<const serve::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (pass_) throw std::logic_error("cohort backend: verify while a window is pending");
        groups_.assign(groups.begin(), groups.end());
        std::vector<Open> closed;
        for (const auto& g : groups_)
            if (!state_.at(g.lane).open) closed.push_back({g.lane, 0U});
        if (!closed.empty()) draft(closed);  // a lane without proposals verifies its pending row alone
        try {
            std::vector<std::uint32_t> owners(groups_.size());
            first_row_.assign(groups_.size(), 0U);
            std::size_t off = 0;
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                const auto& g = groups_[i];
                auto& slot = runner_.lane(g.lane);
                auto& st = state_[g.lane];
                if (g.rows == 0U || off + g.rows > tokens.size() || tokens[off] != slot.pending.predicted_token())
                    throw std::logic_error("cohort backend: a verify group does not start at the lane's pending token");
                st.candidates.assign(tokens.begin() + static_cast<std::ptrdiff_t>(off + 1U),
                                     tokens.begin() + static_cast<std::ptrdiff_t>(off + g.rows));
                st.candidate_p.assign(st.probabilities.begin(),
                                      st.probabilities.begin() +
                                          static_cast<std::ptrdiff_t>(std::min(st.candidates.size(), st.probabilities.size())));
                if (st.candidate_p.size() != st.candidates.size()) st.candidate_p.clear();
                owners[i] = cohort_owner_rows(g.rows, [&](std::uint32_t rows) { return fits(g.lane, rows); });
                if (owners[i] == 0U)
                    throw std::runtime_error("cohort backend: lane " + std::to_string(g.lane) + " window of " +
                                             std::to_string(g.rows) + " rows fits no prefix owner");
                first_row_[i] = static_cast<std::uint32_t>(off);
                off += g.rows;
            }
            const auto plan = cohort_chunk_plan(owners, [&](std::size_t i, std::uint32_t rows) {
                return fits(groups_[i].lane, rows);
            });
            requests_.clear();
            request_group_.clear();
            primaries_.clear();
            primary_owners_.clear();
            chunks_ = plan.chunks;
            for (const auto& q : plan.requests) {
                const auto lane = groups_[q.lane].lane;
                auto& slot = runner_.lane(lane);
                auto& st = state_[lane];
                auto& r = *slot.greedy;
                requests_.push_back({r.window_verifier(), &r.target_session(), &slot.pending, st.candidates,
                                     st.candidate_p, max_positions_, {}, q.rows, {}, nullptr});
                request_group_.push_back(q.lane);
            }
            std::size_t at = 0;
            for (const auto chunk : chunks_) {
                HipKnownPrefixWindow* primary = nullptr;
                if (chunk > 1U) {
                    std::uint32_t total = 0;
                    for (std::size_t k = 0; k < chunk; ++k) total += requests_[at + k].rows;
                    for (std::size_t k = 0; k < chunk && !primary; ++k)
                        if (requests_[at + k].rows != total)
                            if (auto owner = requests_[at + k].verifier->owner_with_rows(total)) {
                                primary = owner.get();
                                primary_owners_.push_back(std::move(owner));
                            }
                    if (!primary) throw std::runtime_error("cohort backend: no idle owner of a chunk's total rows");
                }
                primaries_.push_back(primary);
                at += chunk;
            }
            pass_ = HipMtpWindowVerifier::forward_cohort(requests_, primaries_, chunks_);
            for (std::size_t a = 0; a < requests_.size(); ++a) {
                const auto i = request_group_[a];
                const auto selected = HipMtpWindowVerifier::selected(*pass_, a);
                if (selected.size() < groups_[i].rows) throw std::logic_error("cohort backend: undecided window rows");
                std::copy_n(selected.begin(), groups_[i].rows, top.begin() + first_row_[i]);
            }
        } catch (...) {
            abandon();
            throw;
        }
    }

    void commit(std::span<const std::uint32_t> accept) override {
        if (!pass_ || accept.size() != groups_.size()) throw std::logic_error("cohort backend: commit without its window");
        try {
            std::vector<std::uint32_t> keep(requests_.size());
            for (std::size_t a = 0; a < requests_.size(); ++a) {
                const auto i = request_group_[a];
                keep[a] = std::clamp<std::uint32_t>(accept[i], 1U, groups_[i].rows);  // the pending row is always consumed
            }
            auto verified = HipMtpWindowVerifier::commit_cohort(std::move(pass_), keep);
            for (std::size_t a = 0; a < requests_.size(); ++a) {
                const auto lane = groups_[request_group_[a]].lane;
                auto& slot = runner_.lane(lane);
                auto& st = state_[lane];
                const auto last = verified[a].emitted_tokens.empty() ? 0U : verified[a].emitted_tokens.back();
                auto result = slot.greedy->finish_cycle(slot.pending, std::move(verified[a]), max_positions_, {});
                st.open = false;
                slot.pending = std::move(result.final_target);
                if (!slot.pending.valid() || slot.pending.predicted_token() != last)
                    throw std::logic_error("cohort backend: the published pending row differs from the kept selection");
            }
        } catch (...) {
            abandon();
            throw;
        }
    }

    void release(std::uint32_t lane) override {
        auto& st = state_.at(lane);
        st.open = false;  // an open draft cycle ends with the request's greedy runtime
        st.prompt.clear();
        runner_.lane_release(lane);
    }

private:
    struct Open {
        std::uint32_t lane = 0, room = 0;
    };
    struct Lane {
        std::vector<std::uint32_t> prompt;          // slices collected until the whole prompt
        bool open = false;                          // a draft cycle is open (drafted, not yet verified)
        std::vector<std::uint32_t> drafts;          // the cycle's drafted candidates
        std::vector<float> probabilities;           // their draft probabilities
        std::vector<std::uint32_t> candidates;      // the rows the decoder verifies (a prefix of drafts)
        std::vector<float> candidate_p;
    };

    [[nodiscard]] bool fits(std::uint32_t lane, std::uint32_t rows) const {
        const auto& slot = runner_.lane(lane);
        const auto& st = state_[lane];
        return slot.greedy && slot.greedy->window_verifier() &&
               slot.greedy->window_verifier()->cohort_fits(slot.greedy->target_session(), rows, st.candidates.size(),
                                                           max_positions_);
    }

    // One cohort draft phase for these lanes: each opens a cycle with at most `room` drafts.
    void draft(std::span<const Open> lanes) {
        members_.clear();
        std::uint32_t cap = 1;
        for (const auto& o : lanes) {
            auto& slot = runner_.lane(o.lane);
            if (!slot.greedy || !slot.pending.valid()) throw std::logic_error("cohort backend: draft on a lane without a request");
            if (state_.at(o.lane).open) continue;
            const auto room = std::min<std::uint32_t>(o.room, max_window(o.lane) - 1U);
            members_.push_back({slot.greedy.get(), &slot.pending, room, max_positions_, {}, o.lane, nullptr});
            cap = std::max(cap, room + 1U);
        }
        if (members_.empty()) return;
        const auto open = hip_mtp_greedy_cohort_draft(members_, cap);
        for (std::size_t m = 0; m < members_.size(); ++m) {
            auto& st = state_[members_[m].slot];
            const auto* r = members_[m].runtime;
            st.open = open[m];
            const auto drafted = r->drafted_candidates();
            const auto p = r->drafted_probabilities();
            const auto n = std::min<std::size_t>(drafted.size(), members_[m].maximum_candidates);
            st.drafts.assign(drafted.begin(), drafted.begin() + static_cast<std::ptrdiff_t>(n));
            st.probabilities.assign(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(std::min(n, p.size())));
            if (!st.open) throw std::logic_error("cohort backend: a lane's cycle did not open (EOS pending)");
        }
    }

    // A failed step: the pending window (if any) fails its verifiers; every open cycle of the step's lanes fails.
    void abandon() noexcept {
        pass_.reset();
        for (const auto& g : groups_) {
            auto& st = state_[g.lane];
            if (!st.open) continue;
            st.open = false;
            if (auto& greedy = runner_.lane(g.lane).greedy) greedy->fail_cycle();
        }
    }

    MtpBatchRunner& runner_;
    std::uint32_t lanes_;
    std::uint32_t max_positions_;
    std::vector<Lane> state_;
    std::vector<serve::CohortGroup> groups_;
    std::vector<std::uint32_t> first_row_;
    std::vector<HipMtpGreedyCohortMember> members_;
    std::vector<HipMtpCohortVerifyRequest> requests_;
    std::vector<std::size_t> request_group_;
    std::vector<HipKnownPrefixWindow*> primaries_;
    std::vector<std::shared_ptr<HipKnownPrefixWindow>> primary_owners_;
    std::vector<std::size_t> chunks_;
    std::shared_ptr<HipMtpWindowVerifier::CohortPass> pass_;
};

}  // namespace strix::decode_cli

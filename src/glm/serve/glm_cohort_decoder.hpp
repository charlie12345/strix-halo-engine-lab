#pragma once
// GLM served through the shared multi-request decoder: the FixedKvCohort decoder of the GLM pair engine.
//
// Host-only template over the engine operations `Ops` (apps/glm_serve_main.cpp EngineOps on the device, a fake engine
// in the CPU tests). No scheduling lives here: the shared CohortDecoder plans the steps, the draft rows and the prompt
// pieces; this adapter only turns its calls into the engine's calls, as the private lead made them:
//  - decode_slots (one row per lane) = Engine::step, rows in ascending slot order (Lead::step_all). With the drafter on
//    and room for a draft per lane (2 * lanes <= kMaxRows, the G2 rule), the rows run as one-row verify windows
//    instead (spec_stage + spec_keep), so every lane's drafter chain stays seeded (G2 with k = 0).
//  - stage_slot_rows / commit_slot_rows (the mixed pass) = ONE Engine::verify_multi of every lane's window
//    (spec_stage), then per lane Engine::commit of the kept rows and the drafter catch-up over them (spec_keep): the
//    split of EngineOps::spec_verify, which composes the same two halves. With eager_drafts (default) each rank keeps
//    the window's greedy rows inside the stage call (serve::greedy_window_keep, the decoder's own rule without stop
//    ids, over the merged ids both ranks hold), commits them, and extends the lane's drafter chain to the next step's
//    depth (draft_depth), as the lead did after each verify. commit_slot_rows then only checks the decoder's keep:
//    equal, or fewer on a lane that ends there (stop id, cancel; its next use is a fresh prompt, which resets the slot).
//    A drafted step sends ONE control message (the stage). Without eager_drafts the kept rows are recorded and the next
//    engine call settles them (no commit message, but a propose message per lane).
//  - propose_slot = the lane's MTP drafter chain (SlotSpec seeded by the prefill bootstrap or the last catch-up),
//    extended by spec_draft up to the room the decoder asks for; propose_slot_local names the asks the resident chain
//    already covers (a rank 0 query, no message).
//  - prefill_slot_first = Engine::prefill / prefill_mtp in the lead's chunks (cut points at multiples of the chunk from
//    position 0, `last` on the prompt's final chunk), returning the greedy id of the prompt's last row.
// Every engine call is collective on the pair (both ranks make it; ids are merged): rank 1 runs the same adapter behind
// follow_cohort with ReplicaOptions{local_ops = true (commit and release are bookkeeping; their engine work rides in
// the next call), collective_reads = true (propose runs drafter forwards)}.
//
// Exactness: Engine::step and verify_multi are batch invariant per row (each lane's ids equal its run alone), the kept
// rows are the greedy acceptance of the decoder (longest prefix where draft j + 1 equals the target's pick at row j),
// the same rule as sp::accept_greedy. A non-finite row the plain run would process (inside the kept rows) fails the
// request, as plain greedy does.
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/pair_lane_spec.hpp"
#include "strix/serve/pair_sampled_windows.hpp"
#include "strix/serve/round_mtp.hpp"
#include "strix/serve/speculative_lookahead.hpp"
#include "strix/serve/prompt_piece.hpp"
#include "strix/serve/row_budget.hpp"

#include "glm_serve_control.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <memory>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::glm::serve {

using ::strix::serve::FixedKvCohort;
using ::strix::serve::PromptPieceRule;
using ::strix::serve::SlotRows;

// Prompts below this many rows may share one grouped prompt pass: up to ~256 rows a lone short prompt reads most routed
// experts once anyway (union of 8-of-288 routes), so grouping such prompts reads them once for all members.
inline constexpr std::uint32_t kGroupShortRows = 257U;

// Verify rows of one spec_stage call: per row the merged greedy id and the non-finite flag (0 = finite).
struct SpecStageOut {
    std::vector<std::uint32_t> id, flag;
};

// One committed window's accepted target rows and its next-token inputs.
struct SpecKeep {
    std::uint32_t slot, row0;
    std::uint64_t pos;
    std::uint32_t keep;
    std::vector<std::uint32_t> catch_up;
    std::uint32_t retained_pass_end = 0; // nonzero: row0 indexes the retained hidden image
};

struct CohortDecoderConfig {
    std::uint32_t slots = 0;          // engine slots (the cohort's lanes)
    std::uint64_t capacity = 0;       // positions of one slot
    bool mtp = false;                 // prompts prefilled with the MTP bootstrap (drafter chain seeded)
    std::uint32_t kmax = 0;           // drafts of one window (the CLI kmax); 0 = one row per lane, plain steps only
    std::uint32_t prefill_chunk = 0;  // rows of one prefill call (the lead's chunk); 0 = the whole piece in one call
    bool batch_mtp = false;          // run the catch-up and each proposal depth on packed slots
    bool sparse_drafts = false;       // allow ragged draft rows after every lane has its anchor
    bool eager_drafts = true;         // keep + drafts inside the stage call (one message per drafted step)
    ::strix::serve::PairLaneSpec lane_spec = ::strix::serve::PairLaneSpec::legacy;
    std::uint32_t step_rows = kMaxRows;  // physical target capacity agreed by the pair
    bool lane_spec_regime = false;  // speculate by the shared regime default (serve::apply_lane_spec_regime)
    bool sampled_windows = false;
    bool draft_lookahead = ::strix::serve::speculative_graph_lookahead_enabled();
};

// Draft depth for `live` lanes = the lane's fair share of the step's spare rows, ceil((kMaxRows - live) / live), 0 once
// all anchors fill the forward, or the policy requires one draft per lane and that would exceed the budget.
[[nodiscard]] inline std::uint32_t draft_depth(std::uint32_t kmax, std::uint32_t live, bool sparse = false) {
    const auto spare = ::strix::serve::cohort_draft_rows(live, kMaxRows, !sparse);
    return spare == 0U ? 0U : std::min(kmax, (spare + live - 1U) / live);
}

template <class Ops>
class GlmCohortDecoder {
    static constexpr bool kOpsScores = requires(Ops& o, const Ops& view,
        std::span<const ::strix::serve::ScoreRowCopy> copies, std::span<::strix::serve::CohortSampleWindow> windows,
        TokenSampler& sampler) {
        o.begin_cohort_scores(std::size_t{}, std::size_t{});
        o.save_cohort_pass(std::uint32_t{}, std::uint32_t{}, copies);
        o.finish_cohort_scores();
        { view.cohort_vocabulary() } -> std::convertible_to<std::uint32_t>;
        { o.cohort_score_row(std::uint32_t{}) } -> std::same_as<std::span<const float>>;
        { view.cohort_device_sampling() } -> std::convertible_to<bool>;
        o.sample_cohort_windows(windows);
        { o.sample_cohort_first(std::uint32_t{}, std::uint32_t{}, sampler, std::uint64_t{}) }
            -> std::convertible_to<std::uint32_t>;
    };

public:
    GlmCohortDecoder(Ops& ops, CohortDecoderConfig config) : ops_(ops), cfg_(config) {
        const auto slots = wide() ? ::strix::serve::kCohortServingSlots : kMaxRows;
        if (cfg_.step_rows < kMaxRows || cfg_.step_rows > exec::kCohortTableMaxRows)
            throw std::invalid_argument("GLM cohort decoder: invalid target row capacity");
        if (cfg_.slots == 0U || cfg_.slots > slots || cfg_.capacity == 0U)
            throw std::invalid_argument("GLM cohort decoder: invalid slots or capacity");
        if (wide() && (!cfg_.eager_drafts || (drafts_on() && !cfg_.batch_mtp)))
            throw std::invalid_argument("GLM cohort decoder: split verify needs immediate catch-up and packed MTP drafts");
        if (cfg_.kmax + 1U > kMaxRows) throw std::invalid_argument("GLM cohort decoder: kmax + 1 exceeds the step rows");
        if (cfg_.kmax != 0U && !cfg_.mtp) throw std::invalid_argument("GLM cohort decoder: drafts need the MTP drafter");
        pos_.assign(cfg_.slots, 0U);
        if (cfg_.sampled_windows) {
            if (!kOpsScores || !cfg_.mtp)
                throw std::invalid_argument("GLM cohort decoder: sampled windows need a scored MTP backend");
            window_by_slot_.resize(cfg_.slots);
        }
    }

    void allocate_slots(std::uint32_t lanes) {
        if (lanes == 0U || lanes > cfg_.slots) throw std::invalid_argument("GLM cohort decoder: lanes exceed the slots");
    }

    // ---- prompts
    // Total prompt rows of the next prefill call (FixedKvCohort's PrefillPolicy, from prefill_scoped); 0 = unknown,
    // the call is then the prompt's last piece.
    void set_prompt_rows(std::uint64_t rows) noexcept { prompt_rows_ = rows; }

    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        settle_keeps();
        if (tokens.empty()) throw std::invalid_argument("GLM cohort decoder: empty prompt piece");
        if (first) {
            ops_.reset(slot);
            pos_[slot] = 0U;
        }
        const std::uint64_t end = pos_[slot] + tokens.size();
        if (end >= cfg_.capacity) throw std::invalid_argument("GLM cohort decoder: prompt exceeds the slot capacity");
        const std::uint64_t total = prompt_rows_ != 0U ? prompt_rows_ : end;
        if (end > total) throw std::logic_error("GLM cohort decoder: prompt piece past the prompt");
        std::uint32_t next = 0;
        std::size_t at = 0;
        while (at < tokens.size()) {
            std::size_t n = tokens.size() - at;
            if (cfg_.prefill_chunk != 0U) {
                const auto into = static_cast<std::size_t>(pos_[slot] % cfg_.prefill_chunk);
                n = std::min<std::size_t>(n, cfg_.prefill_chunk - into);
            }
            const auto chunk = tokens.subspan(at, n);
            const bool last = pos_[slot] + n == total;
            next = cfg_.mtp ? ops_.prefill_mtp(slot, chunk, pos_[slot], last) : ops_.prefill(slot, chunk, pos_[slot]);
            pos_[slot] += n;
            at += n;
        }
        last_prefill_ = slot;
        prefill_pick_ = next;
        return next;
    }

    // Grouped whole prompts (FixedKvCohort's emits-first group route, serve::plan_prefill_group): one
    // Ops::prefill_mtp_group over the members, each a whole prompt of at most one chunk (one prefill call when alone).
    // Each member's state and first id equal its prefill_slot_first(slot, prompt, true); firsts[i] is member i's.
    void prefill_group_first(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> firsts) {
        if constexpr (kOpsGroups) {
            settle_keeps();
            if (slots.empty() || prompts.size() != slots.size() || firsts.size() != slots.size())
                throw std::invalid_argument("GLM cohort decoder: group members, prompts and firsts differ");
            if (!group_ready()) throw std::logic_error("GLM cohort decoder: grouped prompts need the MTP chunked bootstrap");
            const std::uint64_t member_rows = group_member_rows();
            std::uint64_t rows = 0;
            for (std::size_t i = 0; i < slots.size(); ++i) {
                check_slot(slots[i]);
                for (std::size_t j = 0; j < i; ++j)
                    if (slots[j] == slots[i]) throw std::invalid_argument("GLM cohort decoder: a slot appears twice in a group");
                if (prompts[i].empty() || prompts[i].size() > member_rows)
                    throw std::invalid_argument("GLM cohort decoder: a group member is a whole prompt of one chunk");
                rows += prompts[i].size();
            }
            if (rows > ops_.prefill_group_rows()) throw std::invalid_argument("GLM cohort decoder: group rows exceed the pass");
            for (const auto slot : slots) {
                ops_.reset(slot);
                pos_[slot] = 0U;
            }
            ops_.prefill_mtp_group(slots, prompts, firsts);
            for (std::size_t i = 0; i < slots.size(); ++i) pos_[slots[i]] = prompts[i].size();
        } else {
            (void)slots, (void)prompts, (void)firsts;
            throw std::logic_error("GLM cohort decoder: the engine offers no grouped prompt pass");
        }
    }
    // Members: every slot when the engine runs the grouped MTP bootstrap, else 1 (no grouping: each prompt alone).
    [[nodiscard]] ::strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        ::strix::serve::PrefillGroupCapacity c;
        if constexpr (kOpsGroups) {
            if (group_ready()) {
                c.members = cfg_.slots;
                c.rows = ops_.prefill_group_rows();
                c.member_rows = group_member_rows();
                c.reason = "glm: grouped MTP bootstrap";
                return c;
            }
        }
        c.members = 1U;
        c.reason = "glm: grouped prompts need the exact chunked MTP bootstrap";
        return c;
    }
    // One class: the engine keeps every member's solo route per row itself (xfer::group_pieces).
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const {
        (void)rows;
        return 0U;
    }

    // The lead's cut points: multiples of the chunk (from position 0), and one call reads at most one chunk.
    [[nodiscard]] PromptPieceRule prefill_piece_rule() const {
        return PromptPieceRule{cfg_.prefill_chunk, 0U};
    }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const {
        return cfg_.prefill_chunk != 0U ? std::min<std::uint64_t>(rows, cfg_.prefill_chunk) : rows;
    }

    void with_decode_overlap(::strix::serve::DecodeOverlap& overlap, const std::function<void()>& forward)
        requires requires(Ops& ops) { ops.with_decode_overlap(overlap, forward); }
    {
        ops_.with_decode_overlap(overlap, forward);
    }

    // ---- one row per lane
    void decode_slots(const std::vector<std::uint32_t>& window, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        ::strix::serve::check_slot_decode(kWho, window, tokens.size(), top.size(), {cfg_.slots, 1U, max_mixed_round_rows()});
        work_ = {};
        for (std::size_t first = 0; first < window.size(); first += cfg_.step_rows) {
            const auto count = std::min<std::size_t>(cfg_.step_rows, window.size() - first);
            decode_pass(std::span(window).subspan(first, count), tokens.subspan(first, count), top.subspan(first, count));
            count_pass(count);
        }
    }

    void decode_pass(std::span<const std::uint32_t> window, std::span<const std::uint32_t> tokens,
                     std::span<std::uint32_t> top) {
        settle_keeps();
        order_by_slot(window);
        rows_.clear();
        for (const auto k : order_) rows_.push_back(row(window[k], tokens[k], 0U));
        if (wide() ? drafts_on() : draft_depth(cfg_.kmax, static_cast<std::uint32_t>(window.size()), cfg_.sparse_drafts) != 0U) {
            // G2 with no drafts: one-row windows keep every lane's drafter chain seeded (catch-up at each kept row)
            const auto v = ops_.spec_stage(std::span<const WireRow>(rows_));
            check_rows(v, rows_.size());
            for (std::size_t r = 0; r < rows_.size(); ++r) {
                if (v.flag[r] != 0U) throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
                top[order_[r]] = v.id[r];
            }
            for (std::size_t r = 0; r < rows_.size(); ++r) {
                const std::uint32_t cu[] = {v.id[r]};
                keep_now(rows_[r].slot, static_cast<std::uint32_t>(r), rows_[r].pos, 1U, cu);
                ++pos_[rows_[r].slot];
            }
            settle_keeps();
            if (cfg_.eager_drafts && !wide()) {
                pass_slots_.clear();
                for (const auto& w : rows_) pass_slots_.push_back(w.slot);
                predraft();
            }
            return;
        }
        const auto ids = ops_.step(std::span<const WireRow>(rows_));
        if (ids.size() != rows_.size()) throw std::runtime_error("GLM cohort decoder: step returned a wrong row count");
        for (std::size_t r = 0; r < rows_.size(); ++r) {
            top[order_[r]] = ids[r];
            ++pos_[rows_[r].slot];
        }
    }

    [[nodiscard]] bool mixed_slot_scores_supported() const noexcept requires(kOpsScores) {
        return cfg_.sampled_windows;
    }
    [[nodiscard]] bool mixed_window_sampling_enabled() const noexcept requires(kOpsScores) {
        return cfg_.sampled_windows;
    }
    [[nodiscard]] std::uint32_t max_mixed_score_rows() const requires(kOpsScores) { return max_mixed_round_rows(); }
    [[nodiscard]] bool samples_on_device() const noexcept requires(kOpsScores) { return cfg_.sampled_windows; }
    [[nodiscard]] bool samples_windows_in_round() const requires(kOpsScores) {
        return cfg_.sampled_windows && ops_.cohort_device_sampling();
    }
    [[nodiscard]] bool samples_rejection_windows() const noexcept requires(kOpsScores) {
        return cfg_.sampled_windows;
    }
    [[nodiscard]] std::uint32_t logit_width() const requires(kOpsScores) { return ops_.cohort_vocabulary(); }

    [[nodiscard]] std::span<const float> slot_window_logits(std::uint32_t slot, std::uint32_t row) requires(kOpsScores) {
        return scored_row(slot, row);
    }
    std::uint32_t sample_slot_window_row(std::uint32_t slot, std::uint32_t row, TokenSampler& sampler,
                                         std::uint64_t position) requires(kOpsScores) {
        return sampler.decide(scored_row(slot, row), position, nullptr).token;
    }
    std::uint32_t sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position) requires(kOpsScores) {
        if (scored_staged_)
            return sampler.decide(ops_.cohort_score_row(score_by_row_.at(row)), position, nullptr).token;
        if (row != 0U || last_prefill_ >= cfg_.slots || position != pos_[last_prefill_])
            throw std::logic_error("GLM cohort decoder: the sampled prompt's final row is unavailable");
        return ops_.sample_cohort_first(last_prefill_, prefill_pick_, sampler, position);
    }
    void sample_slot_windows(std::span<::strix::serve::CohortSampleWindow> windows, bool mixed) requires(kOpsScores) {
        if (!mixed || !scored_staged_) throw std::logic_error("GLM cohort decoder: no staged score image");
        for (auto& window : windows) window.lane = score_by_row_.at(window.lane);
        ops_.sample_cohort_windows(windows);
    }

    // ---- verify windows (the mixed pass)
    [[nodiscard]] std::uint32_t max_slot_window() const { return drafts_on() ? cfg_.kmax + 1U : 1U; }
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return cfg_.step_rows; }
    [[nodiscard]] std::uint32_t max_mixed_round_rows() const {
        return ::strix::serve::pair_round_rows(cfg_.lane_spec, cfg_.slots, cfg_.step_rows);
    }
    [[nodiscard]] ::strix::serve::CohortVerifyWork mixed_slot_work() const { return work_; }
    [[nodiscard]] ::strix::serve::CohortVerifyWork decode_slot_work() const { return work_; }

    void stage_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top) {
        if (staged_ || round_staged_) throw std::logic_error("GLM cohort decoder: a staged pass is still open");
        work_ = {};
        if (!wide()) {
            stage_pass(lanes, tokens, top);
            return;
        }
        ::strix::serve::check_slot_windows(kWho, lanes, tokens.size(), top.size(),
                                          {cfg_.slots, max_slot_window(), max_mixed_round_rows()});
        round_keep_.resize(lanes.size());
        round_flag_.resize(tokens.size());
        ::strix::serve::for_each_slot_pass(lanes, cfg_.step_rows, [&](std::size_t first, std::size_t count,
                                                               std::size_t offset, std::size_t rows) {
            const auto pass = lanes.subspan(first, count);
            try {
                // The catch-up reads Engine::last_hidden(), so it must run before the next physical verify.
                stage_pass(pass, tokens.subspan(offset, rows), top.subspan(offset, rows));
            } catch (...) {
                staged_ = false;
                kept_.clear();
                throw;
            }
            for (std::size_t i = 0; i < count; ++i) {
                round_keep_[first + i] = eager_keep_[i];
                for (std::uint32_t j = 0; j < pass[i].rows; ++j)
                    round_flag_[offset + lane_offset_[i] + j] = staged_out_.flag[staged_row0_[i] + j];
            }
            staged_ = false;
            count_pass(rows);
        });
        if (wide_lookahead_) {
            std::array<std::uint32_t, ::strix::serve::kPairLaneSpecSlots> rooms{};
            for (std::size_t i = 0U; i < lanes.size(); ++i) {
                if (round_keep_[i] == 0U) continue;
                const auto slot = lanes[i].slot;
                rooms[slot] = ::strix::serve::round_mtp_room(pos_[slot], cfg_.capacity, lanes[i].rows, cfg_.kmax);
            }
            extend_drafts(rooms);
        }
        round_staged_ = true;
    }

    void stage_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, std::span<const ::strix::serve::CohortGroup> groups)
        requires(kOpsScores) {
        if (!std::ranges::any_of(groups, &::strix::serve::CohortGroup::reads_scores)) {
            stage_slot_rows(lanes, tokens, top);
            return;
        }
        if (!cfg_.sampled_windows || scored_staged_ || staged_ || round_staged_ || lanes.size() != groups.size())
            throw std::logic_error("GLM cohort decoder: cannot open a scored verify round");
        ::strix::serve::check_slot_windows(kWho, lanes, tokens.size(), top.size(),
                                           {cfg_.slots, max_slot_window(), max_mixed_round_rows()});
        settle_keeps();
        work_ = {};
        std::size_t score_rows = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].lane != lanes[i].slot || groups[i].rows != lanes[i].rows)
                throw std::logic_error("GLM cohort decoder: score groups differ from the verify windows");
            if (groups[i].reads_scores) score_rows += groups[i].rows;
        }
        ops_.begin_cohort_scores(tokens.size(), score_rows);
        std::ranges::fill(window_by_slot_, kNoRow);
        score_by_row_.assign(tokens.size(), kNoRow);
        scored_.resize(lanes.size());
        round_flag_.resize(tokens.size());
        std::uint32_t next_score = 0;
        ::strix::serve::for_each_slot_pass(lanes, kMaxRows, [&](std::size_t first, std::size_t count,
                                                               std::size_t offset, std::size_t rows) {
            const auto pass = lanes.subspan(first, count);
            stage_pass(pass, tokens.subspan(offset, rows), top.subspan(offset, rows), false);
            staged_ = false;
            std::array<::strix::serve::ScoreRowCopy, kMaxRows> copies{};
            std::size_t copy_count = 0;
            const auto row0 = static_cast<std::uint32_t>(offset);
            const auto width = static_cast<std::uint32_t>(rows);
            for (std::size_t i = 0; i < count; ++i) {
                auto& window = scored_[first + i];
                window = {row0 + lane_offset_[i], row0 + staged_row0_[i], row0 + width, kNoRow, pass[i].rows};
                window_by_slot_[pass[i].slot] = first + i;
                std::copy_n(staged_out_.flag.begin() + staged_row0_[i], pass[i].rows, round_flag_.begin() + window.offset);
                if (!groups[first + i].reads_scores) continue;
                window.score = next_score;
                copies[copy_count++] = {staged_row0_[i], next_score, pass[i].rows};
                std::iota(score_by_row_.begin() + window.offset, score_by_row_.begin() + window.offset + pass[i].rows,
                          next_score);
                next_score += pass[i].rows;
            }
            ops_.save_cohort_pass(row0, width, std::span(copies).first(copy_count));
            ++work_.passes;
            work_.physical_rows += width;
            work_.max_pass_rows = std::max(work_.max_pass_rows, width);
        });
        ops_.finish_cohort_scores();
        scored_staged_ = true;
    }

    [[nodiscard]] bool selected_commit_pending() const noexcept requires(kOpsScores) { return scored_staged_; }

    void commit_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep, std::span<const std::uint32_t> terminal)
        requires(kOpsScores) {
        if (!scored_staged_ || lanes.size() != scored_.size() || tokens.size() != round_flag_.size() ||
            terminal.size() != lanes.size())
            throw std::logic_error("GLM cohort decoder: selected commit differs from staged verify");
        ::strix::serve::check_slot_keeps(kWho, lanes, keep);
        std::vector<SpecKeep> selected;
        selected.reserve(lanes.size());
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            if (keep[i] == 0U) continue;
            const auto& window = scored_[i];
            const auto flags = std::span(round_flag_).subspan(window.offset, keep[i]);
            if (std::ranges::any_of(flags, [](auto flag) { return flag != 0U; }))
                throw std::runtime_error("non-finite required row: request aborted (as plain sampling)");
            const auto prefix = tokens.subspan(window.offset + 1U, keep[i] - 1U);
            std::vector<std::uint32_t> catch_up(prefix.begin(), prefix.end());
            catch_up.push_back(terminal[i]);
            selected.push_back({lanes[i].slot, window.hidden, pos_[lanes[i].slot], keep[i], std::move(catch_up), window.pass_end});
        }
        std::ranges::sort(selected, {}, &SpecKeep::row0);
        for (const auto& k : selected) pos_[k.slot] += k.keep;
        kept_ = std::move(selected);
        scored_staged_ = false;
    }

    void stage_pass(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top, bool eager = true) {
        if (staged_) throw std::logic_error("GLM cohort decoder: a staged pass is still open");
        ::strix::serve::check_slot_windows(kWho, lanes, tokens.size(), top.size(),
                                           {cfg_.slots, max_slot_window(), cfg_.step_rows});
        settle_keeps();
        lane_offset_.assign(lanes.size(), 0U);
        std::size_t at = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            lane_offset_[i] = static_cast<std::uint32_t>(at);
            at += lanes[i].rows;
        }
        // verify_multi takes the windows sorted by slot (Engine::verify_multi), each at consecutive positions
        lane_order_.resize(lanes.size());
        std::iota(lane_order_.begin(), lane_order_.end(), std::size_t{0});
        std::ranges::sort(lane_order_, [&](std::size_t a, std::size_t b) { return lanes[a].slot < lanes[b].slot; });
        rows_.clear();
        staged_row0_.assign(lanes.size(), 0U);
        for (const auto i : lane_order_) {
            staged_row0_[i] = static_cast<std::uint32_t>(rows_.size());
            for (std::uint32_t j = 0; j < lanes[i].rows; ++j)
                rows_.push_back(row(lanes[i].slot, tokens[lane_offset_[i] + j], j));
        }
        staged_out_ = ops_.spec_stage(std::span<const WireRow>(rows_));
        check_rows(staged_out_, rows_.size());
        for (std::size_t i = 0; i < lanes.size(); ++i)
            for (std::uint32_t j = 0; j < lanes[i].rows; ++j)
                top[lane_offset_[i] + j] = staged_out_.id[staged_row0_[i] + j];
        staged_ = true;
        if (!eager || !cfg_.eager_drafts) return;
        // Both ranks: keep each window's greedy rows now (commit + catch-up, slot order), then draft the next step.
        eager_keep_.assign(lanes.size(), 0U);
        pass_slots_.clear();
        for (const auto i : lane_order_) {
            const std::uint32_t row0 = staged_row0_[i];
            const auto win = tokens.subspan(lane_offset_[i], lanes[i].rows);
            const std::uint32_t k = ::strix::serve::greedy_window_keep(
                win, std::span<const std::uint32_t>(staged_out_.id).subspan(row0, lanes[i].rows));
            // a non-finite kept row aborts the request at commit: nothing settled for the lane (it ends there)
            bool finite = true;
            for (std::uint32_t j = 0; j < k; ++j) finite = finite && staged_out_.flag[row0 + j] == 0U;
            if (!finite) continue;
            catch_up_.assign(win.begin() + 1, win.begin() + k);
            catch_up_.push_back(staged_out_.id[row0 + k - 1U]);
            keep_now(lanes[i].slot, row0, pos_[lanes[i].slot], k, catch_up_);
            pos_[lanes[i].slot] += k;
            eager_keep_[i] = k;
            pass_slots_.push_back(lanes[i].slot);
        }
        settle_keeps();
        if (!wide()) predraft();
    }

    void commit_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep) {
        if (scored_staged_) {
            if (std::ranges::any_of(keep, [](auto count) { return count != 0U; }))
                throw std::logic_error("GLM cohort decoder: scored verify needs its selected tokens");
            scored_staged_ = false;
            return;
        }
        if (wide()) {
            if (!round_staged_) throw std::logic_error("GLM cohort decoder: commit without a staged round");
            round_staged_ = false;
            if (lanes.size() != round_keep_.size() || tokens.size() != round_flag_.size())
                throw std::logic_error("GLM cohort decoder: commit differs from the staged round");
            ::strix::serve::check_slot_keeps(kWho, lanes, keep);
            std::size_t offset = 0;
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                for (std::size_t j = 0; j < keep[i]; ++j)
                    if (round_flag_[offset + j] != 0U)
                        throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
                if (keep[i] > round_keep_[i])
                    throw std::logic_error("GLM cohort decoder: the decoder kept rows past the greedy window");
                offset += lanes[i].rows;
            }
            return;
        }
        if (!staged_) throw std::logic_error("GLM cohort decoder: commit without a staged pass");
        staged_ = false;  // resolved whatever happens below: the engine holds no second checkpoint
        if (lanes.size() != lane_offset_.size())
            throw std::invalid_argument("GLM cohort decoder: one kept count per staged window");
        ::strix::serve::check_slot_keeps(kWho, lanes, keep);
        // first the aborts (a kept row the plain run would process is non-finite), then the commits in slot order
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            for (std::uint32_t j = 0; j < keep[i]; ++j)
                if (staged_out_.flag[staged_row0_[i] + j] != 0U)
                    throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
        }
        if (cfg_.eager_drafts) {
            // the stage call kept the greedy rows; the decoder keeps the same, or fewer on a lane that ends here
            for (std::size_t i = 0; i < lanes.size(); ++i)
                if (keep[i] > eager_keep_[i])
                    throw std::logic_error("GLM cohort decoder: the decoder kept rows past the greedy window");
            return;
        }
        for (const auto i : lane_order_) {
            if (keep[i] == 0U) continue;  // discarded window (its lane was released): nothing committed
            const std::uint32_t row0 = staged_row0_[i];
            // catch-up pairs (h_j, x_{j+1}) of the kept rows: the accepted drafts, then the target's pick after them
            catch_up_.assign(tokens.begin() + lane_offset_[i] + 1, tokens.begin() + lane_offset_[i] + keep[i]);
            catch_up_.push_back(staged_out_.id[row0 + keep[i] - 1U]);
            // settled by the next engine call (settle_keeps): the commit itself is rank-local bookkeeping
            kept_.push_back({lanes[i].slot, row0, pos_[lanes[i].slot], keep[i], catch_up_});
            pos_[lanes[i].slot] += keep[i];
        }
    }

    // ---- drafts: the lane's MTP chain
    [[nodiscard]] bool device_drafts() const { return drafts_on(); }

    // propose_slot(slot, room) makes no drafter forward now: a rank 0 query (both ranks hold the same chain).
    [[nodiscard]] bool propose_slot_local(std::uint32_t slot, std::uint32_t room) const {
        if (slot >= cfg_.slots || !kept_.empty()) return false;
        if (!drafts_on() || room == 0U || !usable(slot)) return true;
        return ops_.spec_state(slot).drafts.size() >= std::min(room, cfg_.kmax);
    }

    [[nodiscard]] bool proposes_in_round() const { return cfg_.batch_mtp && drafts_on(); }

    [[nodiscard]] bool proposal_round_is_local(std::span<const ::strix::serve::CohortProposal> lanes) const {
        return std::ranges::all_of(lanes, [this](const auto& p) { return propose_slot_local(p.lane, p.room); });
    }

    void propose_slots(std::span<const ::strix::serve::CohortProposal> lanes) {
        settle_keeps();
        std::array<std::uint32_t, ::strix::serve::kPairLaneSpecSlots> rooms{};
        for (const auto& p : lanes) {
            check_slot(p.lane);
            rooms[p.lane] = std::min(p.room, cfg_.kmax);
        }
        extend_drafts(rooms);
    }

    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) {
        check_slot(slot);
        settle_keeps();
        tokens.clear();
        probability.clear();
        if (!drafts_on() || room == 0U) return;
        const std::uint32_t want = std::min(room, cfg_.kmax);
        if (!usable(slot)) return;
        while (ops_.spec_state(slot).drafts.size() < want) {
            (void)ops_.spec_draft(slot);
            if (!usable(slot)) return;  // the drafter flagged a row: no drafts until the next catch-up seeds the chain
        }
        const auto& st = ops_.spec_state(slot);
        const std::size_t n = std::min<std::size_t>(want, st.drafts.size());
        tokens.assign(st.drafts.begin(), st.drafts.begin() + static_cast<std::ptrdiff_t>(n));
        for (std::size_t j = 0; j < n; ++j) probability.push_back(j < st.conf.size() ? double(st.conf[j]) : 0.0);
    }

    [[nodiscard]] bool supports_kv_recompute() const { return true; }

    // The next prompt resets the slot (Engine::reset): a released lane's unsettled keep is dropped (its commit and
    // catch-up would only feed state the reset discards).
    void release_slot(std::uint32_t slot) {
        check_slot(slot);
        std::erase_if(kept_, [slot](const SpecKeep& k) { return k.slot == slot; });
    }

    [[nodiscard]] std::uint64_t position(std::uint32_t slot) const { return pos_.at(slot); }

private:
    // One lane's committed window, not yet applied to the engine: Engine::commit of its kept rows and the drafter
    // catch-up over them (spec_keep), run at the start of the next engine call on each rank, in commit order.
    // Both ranks after a drafted decode or verify pass: extend the chain of every lane of the pass to the next step's
    // depth for that many live lanes (a larger ask of the decoder drafts the rest by propose, with a message).
    void predraft() {
        const std::uint32_t want = draft_depth(cfg_.kmax, static_cast<std::uint32_t>(pass_slots_.size()), cfg_.sparse_drafts);
        if (!drafts_on() || want == 0U) return;
        if (cfg_.batch_mtp) {
            std::array<std::uint32_t, ::strix::serve::kPairLaneSpecSlots> rooms{};
            for (const auto slot : pass_slots_)
                if (pos_[slot] + want + 1U < cfg_.capacity) rooms[slot] = want;
            extend_drafts(rooms);
            return;
        }
        for (const auto slot : pass_slots_) {
            if (pos_[slot] + want + 1U >= cfg_.capacity) continue;
            if (!usable(slot)) continue;  // an unseeded or flagged chain drafts nothing (as propose_slot)
            while (ops_.spec_state(slot).drafts.size() < want) {
                (void)ops_.spec_draft(slot);
                if (!usable(slot)) break;  // the drafter flagged a row: no drafts until the next catch-up
            }
        }
    }
    // Each lane advances at most one draft per pass, from its own last
    // hidden row. Mirrors the round proposals when eager drafting can prepare
    // them inside verify's replicated call.
    void extend_drafts(std::span<const std::uint32_t> rooms) {
        ::strix::serve::extend_round_mtp<::strix::serve::kPairLaneSpecSlots>(rooms.first(cfg_.slots), kMaxRows,
            [this](std::uint32_t slot, std::uint32_t room) {
                return usable(slot) && ops_.spec_state(slot).drafts.size() < room;
            }, [this](std::span<const std::uint32_t> slots) {
                if (slots.size() == 1U) (void)ops_.spec_draft(slots.front());
                else ops_.spec_draft_batch(slots);
            });
    }

    void keep_now(std::uint32_t slot, std::uint32_t row0, std::uint64_t pos, std::uint32_t keep,
                  std::span<const std::uint32_t> catch_up) {
        if (!cfg_.batch_mtp) ops_.spec_keep(slot, row0, pos, keep, catch_up);
        else kept_.push_back({slot, row0, pos, keep, {catch_up.begin(), catch_up.end()}});
    }
    void settle_keeps() {
        if (kept_.empty()) return;
        if (kept_.front().retained_pass_end != 0U) {
            auto batch = std::span<const SpecKeep>(kept_);
            while (!batch.empty()) {
                const auto end = std::ranges::find_if(batch, [&](const auto& k) {
                    return k.row0 >= batch.front().retained_pass_end;
                });
                const auto count = static_cast<std::size_t>(end - batch.begin());
                ops_.spec_keep_batch(batch.first(count));
                batch = batch.subspan(count);
            }
        } else if (!cfg_.batch_mtp) {
            for (const auto& k : kept_) ops_.spec_keep(k.slot, k.row0, k.pos, k.keep, k.catch_up);
        } else if (cfg_.step_rows <= kMaxRows) {
            ops_.spec_keep_batch(kept_);
        } else {
            // The target may be wider than the MTP replay workspace. Keep
            // each accepted prefix whole and settle every part before the target overwrites its hidden rows.
            std::vector<SlotRows> windows;
            windows.reserve(kept_.size());
            for (const auto& keep : kept_) windows.push_back({keep.slot, keep.keep});
            ::strix::serve::for_each_slot_pass(windows, kMaxRows,
                [&](std::size_t first, std::size_t count, std::size_t, std::size_t) {
                    ops_.spec_keep_batch(std::span<const SpecKeep>(kept_).subspan(first, count));
                });
        }
        kept_.clear();
    }

    [[nodiscard]] std::span<const float> scored_row(std::uint32_t slot, std::uint32_t row) requires(kOpsScores) {
        if (!scored_staged_) throw std::logic_error("GLM cohort decoder: no pending score rows");
        const auto& window = scored_.at(window_by_slot_.at(slot));
        if (window.score == kNoRow || row >= window.rows)
            throw std::logic_error("GLM cohort decoder: missing staged score row");
        return ops_.cohort_score_row(window.score + row);
    }
    [[nodiscard]] bool wide() const noexcept { return cfg_.lane_spec != ::strix::serve::PairLaneSpec::legacy; }
    void count_pass(std::size_t rows) {
        if (!wide()) return;
        const auto n = static_cast<std::uint32_t>(rows);
        ++work_.passes;
        ++work_.eager;
        work_.physical_rows += n;
        work_.max_pass_rows = std::max(work_.max_pass_rows, n);
    }
    [[nodiscard]] bool drafts_on() const noexcept { return cfg_.kmax != 0U; }
    [[nodiscard]] bool usable(std::uint32_t slot) const {
        const auto& st = ops_.spec_state(slot);
        return st.seeded && !st.disabled && st.p == pos_[slot] && !st.drafts.empty();
    }
    static constexpr const char* kWho = "GLM cohort decoder";
    static constexpr bool kOpsGroups = requires(Ops& o, const Ops& v, std::span<const std::uint32_t> s,
                                                std::span<const std::span<const std::uint32_t>> p, std::span<std::uint32_t> f) {
        o.prefill_mtp_group(s, p, f);
        { v.prefill_group_supported() } -> std::convertible_to<bool>;
        { v.prefill_group_rows() } -> std::convertible_to<std::uint64_t>;
    };
    [[nodiscard]] bool group_ready() const {
        if constexpr (kOpsGroups) return cfg_.mtp && ops_.prefill_group_supported();
        else return false;
    }
    // A member is one prefill call of its solo run: at most one chunk, the engine's piece and below the capacity.
    [[nodiscard]] std::uint64_t group_member_rows() const {
        if constexpr (kOpsGroups) {
            std::uint64_t n = std::min<std::uint64_t>(ops_.prefill_group_rows(), cfg_.capacity - 1U);
            if (cfg_.prefill_chunk != 0U) n = std::min<std::uint64_t>(n, cfg_.prefill_chunk);
            return n;
        } else {
            return 0U;
        }
    }
    void check_slot(std::uint32_t slot) const { ::strix::serve::check_slot_index(kWho, slot, cfg_.slots); }
    static void check_rows(const SpecStageOut& v, std::size_t rows) {
        if (v.id.size() < rows || v.flag.size() < rows)
            throw std::runtime_error("GLM cohort decoder: verify returned a wrong row count");
    }
    [[nodiscard]] WireRow row(std::uint32_t slot, std::uint32_t token, std::uint32_t j) const {
        const std::uint64_t pos = pos_[slot] + j;
        if (pos + 1U >= cfg_.capacity) throw std::invalid_argument("GLM cohort decoder: row past the slot capacity");
        return WireRow{slot, token, pos};
    }
    void order_by_slot(std::span<const std::uint32_t> window) {
        order_.resize(window.size());
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        std::ranges::sort(order_, [&](std::size_t a, std::size_t b) { return window[a] < window[b]; });
    }

    Ops& ops_;
    CohortDecoderConfig cfg_;
    const bool wide_lookahead_ = cfg_.lane_spec == ::strix::serve::PairLaneSpec::speculate &&
        cfg_.batch_mtp && cfg_.draft_lookahead;
    std::vector<std::uint64_t> pos_;  // per slot: the next position (rows committed)
    std::uint64_t prompt_rows_ = 0;
    std::vector<std::size_t> order_, lane_order_;
    std::vector<WireRow> rows_;
    std::vector<std::uint32_t> lane_offset_, staged_row0_, catch_up_, eager_keep_, pass_slots_;
    SpecStageOut staged_out_;
    bool staged_ = false;
    bool round_staged_ = false;
    std::vector<std::uint32_t> round_flag_, round_keep_;
    static constexpr auto kNoRow = ~std::uint32_t{0};
    struct ScoredWindow {
        std::uint32_t offset, hidden, pass_end, score, rows;
    };
    bool scored_staged_ = false;
    std::uint32_t last_prefill_ = kNoRow, prefill_pick_ = 0U;
    std::vector<ScoredWindow> scored_;
    std::vector<std::uint32_t> score_by_row_;
    std::vector<std::size_t> window_by_slot_;
    ::strix::serve::CohortVerifyWork work_{};
    std::vector<SpecKeep> kept_;  // committed windows the next engine call settles (commit order)
};

// The shared decoder's scheduling data for the GLM pair: drafts are the MTP chain only (no context drafts, as the
// lead), at most kmax per window; the row-cost prior is the lead's G2 seed (30 + 11 * rows + 2.5 * windows ms) until
// the decoder's own fit of the observed steps replaces it; one prompt slice = one lead chunk between decode rounds.
// Prompt pacing = the lead's PrefillInterleave base: a chunk owes the decoding requests ONE decode round
// (PrefillDecodeDebt), so every step runs one prompt slice and one decode pass. That is prompt_share 0 (no time
// debt); the default share 1 holds the next admission until the decoders got as many ms as the prompt pass took,
// i.e. ~prompt_ms / step_ms rounds (a 33-row GLM pair prompt ~360-460 ms vs a 1-lane step ~80 ms: ~5 rounds).
[[nodiscard]] inline ::strix::serve::CohortConfig glm_cohort_scheduling(const CohortDecoderConfig& c) {
    ::strix::serve::CohortConfig config;
    config.context_draft = false;
    config.group_sampled_prompts = !c.sampled_windows;
    config.max_draft = c.kmax;
    config.prior = ::strix::serve::CycleCost{30.0, 11.0, 2.5, 0.0};
    config.prompt_slice = c.prefill_chunk != 0U ? c.prefill_chunk : static_cast<std::uint32_t>(c.capacity);
    config.prompt_share = 0.0;
    // The backend offers groups only for the bitwise-eligible chunked MTP bootstrap.
    config.prompt_group.short_rows = kGroupShortRows;
    if (c.lane_spec != ::strix::serve::PairLaneSpec::legacy) {
        config.burst_admission = true;
        if (c.lane_spec == ::strix::serve::PairLaneSpec::speculate) {
            ::strix::serve::configure_pair_lane_spec(config, c.slots, c.step_rows, kMaxRows, 0.0, config.prior.row_ms);
            if (c.lane_spec_regime) ::strix::serve::apply_lane_spec_regime(config);
        }
        return config;
    }
    // Draft depth per live lane count = the lane's fair share of the step's spare rows, ceil((kMaxRows - live) / live),
    // with optional ragged windows when only a subset of lanes can draft. Every extra proposed draft is
    // one MTP forward on both ranks before the row plan runs; the lead drafts lazily (draft_round only for a row its
    // cost model buys), so a deeper chain than the forward can verify is pure cost (C4: 12 drafts for 4 spare rows).
    config.max_draft_by_live.resize(kMaxRows);
    for (std::uint32_t live = 1; live <= kMaxRows; ++live) config.max_draft_by_live[live - 1U] = draft_depth(c.kmax, live, c.sparse_drafts);
    return config;
}

// The decoder bound to the shared backend: the prefill policy hands each call its prompt's total rows.
template <class Ops>
[[nodiscard]] std::unique_ptr<FixedKvCohort<GlmCohortDecoder<Ops>>> make_glm_cohort(Ops& ops, CohortDecoderConfig config) {
    using Decoder = GlmCohortDecoder<Ops>;
    auto decoder = std::make_unique<Decoder>(ops, config);
    const auto lanes = config.slots;
    const auto context = static_cast<std::uint32_t>(std::min<std::uint64_t>(config.capacity, ~std::uint32_t{0}));
    return std::make_unique<FixedKvCohort<Decoder>>(
        std::move(decoder), context, config.step_rows, lanes,
        [](Decoder& d, const ::strix::serve::CohortPrefillScope& scope, bool) { d.set_prompt_rows(scope.prompt_rows); },
        ::strix::serve::pair_round_rows(config.lane_spec, lanes, config.step_rows));
}

}  // namespace strix::glm::serve

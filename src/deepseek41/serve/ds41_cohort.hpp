#pragma once
// DeepSeek V4.1 served through the shared multi-request decoder: the FixedKvCohort decoder of the DeepSeek batch engine.
//
// Host-only template over the engine operations `Ops` (apps/deepseek41_serve_main.cpp on the device, a fake engine in the
// CPU test). No scheduling lives here: the shared CohortDecoder plans the steps, the draft rows and the prompt pieces;
// this adapter only turns its calls into the engine's calls:
//  - decode_slots (one row per lane) = ONE Ops::step over the lanes' rows (BatchForward::step: every row's bits are
//    those of its request alone, so the row order is free).
//  - stage_slot_rows / commit_slot_rows (the mixed pass) = ONE Ops::step of every lane's window (a segment of
//    consecutive rows per slot), then Ops::commit(slot, keep) for each window that dropped rows (BatchForward::commit
//    rolls back the dropped rows of the slot's segment of the last step). A discarded window (keep 0: its lane failed or
//    was released) leaves the slot unusable until its next prompt resets it: BatchForward keeps at least one row.
//  - prefill_slot_first = Ops::prefill of the piece after the slot's state (the device prefill continues the exported
//    state at a nonzero position), returning the greedy id of the piece's last row.
//  - prefill_group_first (grouped whole short prompts, CohortConfig::prompt_group) = ONE Ops::prefill_group pass over
//    fresh slots (DevicePrefill::run_group: each member's state and first id are those of its solo prefill), within
//    the capacity both ranks agreed (CohortDecoderConfig::group; members < 2 = no grouping).
//  - slot state (the shared KV home, CohortLaneStore) = Ops::capture (the slot's whole attention state at its position:
//    rings, compressor carries, caches, Engram history) and Ops::restore (installed into a fresh slot whole or not at
//    all). A capture is defined only at the slot's position (the compressor carries cannot be cut earlier), which is
//    what the home asks (rows = the lane's committed rows). Verify rows are bitwise the prefill's rows (one forward
//    family, batch invariant per row), so decode rows are reusable.
// Every engine call is collective on the pair (both ranks make it): rank 1 runs the same adapter behind follow_cohort
// with ReplicaOptions{local_ops = true (commit and release touch only rank-local state: positions and slot room)}.
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/session/kv.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::deepseek41::serve {

using ::strix::serve::FixedKvCohort;
using ::strix::serve::PromptPieceRule;
using ::strix::serve::SlotRows;

// One step row (BatchRow's fields): the slot and the token the row reads.
struct CohortRow {
    std::uint32_t slot = 0;
    std::uint32_t token = 0;
};

struct CohortDecoderConfig {
    std::uint32_t slots = 0;        // engine slots (the cohort's lanes)
    std::uint32_t capacity = 0;     // positions of one slot (--context)
    std::uint32_t row_limit = 0;    // physical rows of one step over every lane (BatchForward::row_limit)
    std::uint32_t window_rows = 0;  // rows of one lane's segment (BatchForward::max_rows: a verify window)
    std::uint32_t max_draft = 0;    // drafts of one window (<= window_rows - 1); 0 = plain rows only
    // Grouped whole prompts: the pair's agreed device prefill group capacity and policy (members < 2 = solo prompts).
    ::strix::serve::PrefillGroupCapacity group{0U};
    ::strix::serve::PrefillGroupPolicy group_policy{};
    // Prefix sharing inside a burst (CohortConfig::burst_prefix_rows): the boundary alignment of a shared prompt
    // prefix (the prefix cache block of the private lead, --prefix-block; a multiple of window_rows, so the device
    // prefill continues the restored state at a window boundary); 0 = off (no KV home).
    std::uint32_t prefix_block = 0;
};

template <class Ops>
class Ds41CohortDecoder {
public:
    Ds41CohortDecoder(Ops& ops, CohortDecoderConfig config) : ops_(ops), cfg_(config) {
        if (cfg_.slots == 0U || cfg_.capacity == 0U || cfg_.window_rows == 0U || cfg_.row_limit < cfg_.window_rows ||
            cfg_.slots > cfg_.row_limit)
            throw std::invalid_argument("DeepSeek cohort decoder: slots 1..row_limit, a capacity and window rows");
        if (cfg_.max_draft + 1U > cfg_.window_rows)
            throw std::invalid_argument("DeepSeek cohort decoder: max_draft + 1 exceeds the window rows");
        pos_.assign(cfg_.slots, 0U);
        usable_.assign(cfg_.slots, false);
    }

    void allocate_slots(std::uint32_t lanes) {
        if (lanes == 0U || lanes > cfg_.slots) throw std::invalid_argument("DeepSeek cohort decoder: lanes exceed the slots");
    }

    // ---- prompts
    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        if (tokens.empty()) throw std::invalid_argument("DeepSeek cohort decoder: empty prompt piece");
        if (first) {
            ops_.reserve(slot);  // a fresh request with room for the context
            pos_[slot] = 0U;
            usable_[slot] = true;
        }
        require_usable(slot);
        const std::uint64_t end = std::uint64_t{pos_[slot]} + tokens.size();
        if (end >= cfg_.capacity) throw std::invalid_argument("DeepSeek cohort decoder: prompt exceeds the slot capacity");
        const std::uint32_t next = ops_.prefill(slot, tokens, pos_[slot]);
        pos_[slot] = static_cast<std::uint32_t>(end);
        return next;
    }
    // Grouped whole prompts (fresh slots): ONE device pass; each member's state and first id equal its solo prefill.
    [[nodiscard]] ::strix::serve::PrefillGroupCapacity prefill_group_capacity() const { return cfg_.group; }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const { return ops_.route_class(rows); }
    void prefill_group_first(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> firsts) {
        if (slots.empty() || prompts.size() != slots.size() || firsts.size() != slots.size())
            throw std::invalid_argument("DeepSeek cohort decoder: one prompt and one first id per group member");
        for (std::size_t i = 0; i < slots.size(); ++i) {
            check_slot(slots[i]);
            if (prompts[i].empty() || prompts[i].size() >= cfg_.capacity)
                throw std::invalid_argument("DeepSeek cohort decoder: a group member's prompt is empty or exceeds the slot");
            for (std::size_t j = 0; j < i; ++j)
                if (slots[j] == slots[i]) throw std::invalid_argument("DeepSeek cohort decoder: two group members on one slot");
        }
        for (const auto slot : slots) {
            ops_.reserve(slot);
            pos_[slot] = 0U;
            usable_[slot] = true;
        }
        try {
            if (slots.size() == 1U) firsts[0] = ops_.prefill(slots[0], prompts[0], 0U);
            else ops_.prefill_group(slots, prompts, firsts);
        } catch (...) {
            for (const auto slot : slots) usable_[slot] = false;
            throw;
        }
        for (std::size_t i = 0; i < slots.size(); ++i) pos_[slots[i]] = static_cast<std::uint32_t>(prompts[i].size());
    }

    // One call reads the whole piece the decoder hands (the device prefill plans its own pieces inside the call).
    [[nodiscard]] PromptPieceRule prefill_piece_rule() const { return PromptPieceRule{0U, 0U}; }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const { return rows; }

    // ---- one row per lane
    void decode_slots(const std::vector<std::uint32_t>& window, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        if (window.size() != tokens.size() || top.size() != tokens.size() || window.empty() ||
            window.size() > cfg_.row_limit)
            throw std::invalid_argument("DeepSeek cohort decoder: decode rows do not match the lanes");
        rows_.clear();
        for (std::size_t k = 0; k < window.size(); ++k) {
            check_slot(window[k]);
            require_usable(window[k]);
            if (std::uint64_t{pos_[window[k]]} + 1U >= cfg_.capacity)
                throw std::invalid_argument("DeepSeek cohort decoder: a decode row past the slot capacity");
            rows_.push_back({window[k], tokens[k]});
        }
        check_distinct();
        const auto ids = ops_.step(std::span<const CohortRow>(rows_));
        if (ids.size() != rows_.size()) throw std::runtime_error("DeepSeek cohort decoder: step returned a wrong row count");
        for (std::size_t k = 0; k < rows_.size(); ++k) {
            top[k] = ids[k];
            ++pos_[rows_[k].slot];
        }
    }

    // ---- verify windows (the mixed pass): every lane's window in ONE step
    [[nodiscard]] std::uint32_t max_slot_window() const { return cfg_.max_draft + 1U; }
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return cfg_.row_limit; }

    void stage_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top) {
        if (staged_) throw std::logic_error("DeepSeek cohort decoder: a staged pass is still open");
        rows_.clear();
        for (const auto& lane : lanes) {
            check_slot(lane.slot);
            require_usable(lane.slot);
            if (lane.rows == 0U || lane.rows > max_slot_window())
                throw std::invalid_argument("DeepSeek cohort decoder: a window of 1..max_draft + 1 rows");
            if (std::uint64_t{pos_[lane.slot]} + lane.rows >= cfg_.capacity)
                throw std::invalid_argument("DeepSeek cohort decoder: a window past the slot capacity");
            if (rows_.size() + lane.rows > tokens.size())
                throw std::invalid_argument("DeepSeek cohort decoder: staged rows do not match the windows");
            for (std::uint32_t j = 0; j < lane.rows; ++j) {
                const std::uint32_t token = tokens[rows_.size()];
                rows_.push_back({lane.slot, token});
            }
        }
        if (rows_.size() != tokens.size() || top.size() != rows_.size() || rows_.empty() || rows_.size() > cfg_.row_limit)
            throw std::invalid_argument("DeepSeek cohort decoder: staged rows do not match the windows");
        check_distinct_segments(lanes);
        const auto ids = ops_.step(std::span<const CohortRow>(rows_));
        if (ids.size() != rows_.size()) throw std::runtime_error("DeepSeek cohort decoder: step returned a wrong row count");
        std::copy(ids.begin(), ids.end(), top.begin());
        staged_ = true;
    }

    void commit_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> /*tokens*/,
                          std::span<const std::uint32_t> keep) {
        if (!staged_) throw std::logic_error("DeepSeek cohort decoder: commit without a staged pass");
        staged_ = false;  // resolved whatever happens below: the engine holds no second checkpoint
        if (keep.size() != lanes.size()) throw std::invalid_argument("DeepSeek cohort decoder: one kept count per window");
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto slot = lanes[i].slot;
            if (keep[i] > lanes[i].rows) throw std::invalid_argument("DeepSeek cohort decoder: kept rows past the window");
            if (keep[i] == 0U) {  // discarded: no rollback to zero rows exists; the slot waits for its next prompt
                usable_[slot] = false;
                continue;
            }
            if (keep[i] < lanes[i].rows) ops_.commit(slot, keep[i]);
            pos_[slot] += keep[i];
        }
    }

    void release_slot(std::uint32_t slot) {
        check_slot(slot);
        ops_.release(slot);
        usable_[slot] = false;
        pos_[slot] = 0U;
    }

    // ---- slot state (the shared KV home)
    [[nodiscard]] bool slot_state_supported() const { return true; }
    [[nodiscard]] bool decode_rows_reusable() const { return true; }
    [[nodiscard]] session::RankState capture_slot_state(std::uint32_t slot, std::uint64_t rows,
                                                        ::strix::serve::CohortBackend::LaneStatePurpose /*purpose*/) {
        check_slot(slot);
        require_usable(slot);
        if (rows != pos_[slot])
            throw std::invalid_argument("DeepSeek cohort decoder: a slot state is captured at the slot's position only");
        auto state = ops_.capture(slot);
        if (!state.owner) throw std::runtime_error("DeepSeek cohort decoder: the engine captured no state");
        return state;
    }
    [[nodiscard]] bool restore_slot_state(std::uint32_t slot, const session::RankState& state, std::uint64_t rows) {
        check_slot(slot);
        if (rows == 0U || rows + 1U >= cfg_.capacity) return false;  // the request still needs its last prompt row
        ops_.reserve(slot);
        pos_[slot] = 0U;
        usable_[slot] = true;
        bool ok = false;
        try {
            ok = ops_.restore(slot, state, rows);
        } catch (...) {
            usable_[slot] = false;  // unusable until release (the CohortBackend::restore_lane contract)
            throw;
        }
        if (ok) pos_[slot] = static_cast<std::uint32_t>(rows);
        return ok;  // refused: the slot is fresh (reserved, position 0), the request prefills cold
    }

    [[nodiscard]] std::uint32_t position(std::uint32_t slot) const { return pos_.at(slot); }

private:
    void check_slot(std::uint32_t slot) const {
        if (slot >= cfg_.slots) throw std::out_of_range("DeepSeek cohort decoder: slot out of range");
    }
    void require_usable(std::uint32_t slot) const {
        if (!usable_[slot]) throw std::logic_error("DeepSeek cohort decoder: the slot holds no live request");
    }
    void check_distinct() const {
        for (std::size_t a = 0; a < rows_.size(); ++a)
            for (std::size_t b = a + 1U; b < rows_.size(); ++b)
                if (rows_[a].slot == rows_[b].slot) throw std::invalid_argument("DeepSeek cohort decoder: two rows of one slot");
    }
    static void check_distinct_segments(std::span<const SlotRows> lanes) {
        for (std::size_t a = 0; a < lanes.size(); ++a)
            for (std::size_t b = a + 1U; b < lanes.size(); ++b)
                if (lanes[a].slot == lanes[b].slot) throw std::invalid_argument("DeepSeek cohort decoder: two windows of one slot");
    }

    Ops& ops_;
    CohortDecoderConfig cfg_;
    std::vector<std::uint32_t> pos_;
    std::vector<bool> usable_;
    std::vector<CohortRow> rows_;
    bool staged_ = false;
};

// The shared decoder's scheduling data for DeepSeek: context drafts (the lane's own n-gram copies, the prompt-lookup
// mechanism of the private lead) of at most max_draft per window; one prompt call reads the whole prompt (the device
// prefill pieces it inside the call).
// Prompt pacing, as the private lead: a waiting whole prompt owes no decode time (prompt_share 0), and the prompts of
// a burst are read back to back before the burst's first decode step (burst_admission). A DeepSeek step costs about
// the same for one lane as for eight (pair: 40 ms one row, 61 ms eight rows of one phase); with one prompt and one
// decode pass per step the lanes were staggered and the 8-row steps read 14.3 experts/layer at 72.6 ms against 6.1 at
// 60.8 ms for lanes in phase (same-turn pair arms, no drafts: C8 prose 82 vs 127 tok/s of the private lead).
[[nodiscard]] inline ::strix::serve::CohortConfig ds41_cohort_scheduling(const CohortDecoderConfig& c) {
    ::strix::serve::CohortConfig config;
    config.context_draft = c.max_draft != 0U;
    config.max_draft = c.max_draft;
    config.prompt_slice = c.capacity;
    config.prompt_share = 0.0;
    config.burst_admission = true;
    // grouped whole short prompts (the private lead's prefill_group): the agreed policy, off without a group capacity
    config.prompt_group = c.group_policy;
    if (c.group.members < 2U) config.prompt_group.mode = ::strix::serve::PrefillGroupPolicy::Mode::off;
    // requests of a burst sharing a prompt prefix (the same document, edit C8): the first reads it, the others restore
    // its checkpoint at the last shared block boundary (the private lead served them from its prefix cache)
    config.burst_prefix_rows = c.prefix_block;
    config.burst_prefix_align = c.prefix_block;
    return config;
}

template <class Ops>
[[nodiscard]] std::unique_ptr<FixedKvCohort<Ds41CohortDecoder<Ops>>> make_ds41_cohort(Ops& ops, CohortDecoderConfig config) {
    using Decoder = Ds41CohortDecoder<Ops>;
    auto decoder = std::make_unique<Decoder>(ops, config);
    const auto lanes = config.slots;
    const auto rows = config.row_limit;
    const auto context = config.capacity;
    return std::make_unique<FixedKvCohort<Decoder>>(std::move(decoder), context, rows, lanes);
}

}  // namespace strix::deepseek41::serve

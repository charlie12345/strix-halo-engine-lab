// DeepSeek V4.1 through the shared multi-request decoder (src/deepseek41/serve/ds41_cohort.hpp) on a fake batch engine
// with BatchForward's step / commit contract: a step's rows are segments of consecutive rows per slot, commit(slot, kept)
// keeps 1..R rows of the slot's segment of the LAST step, a state is captured whole at the slot's position.
// Checks: every request's ids == its solo greedy run (concurrent lanes, context-draft windows verified in one step and
// rolled back by commit); the shared KV home restores a follow-up's prompt + reply and prefills only the new rows; a
// refused install runs cold with the same ids; a capture away from the slot's position is refused; a burst of short
// prompts runs as grouped device passes (fresh slots, one pass per group) with every request's ids == solo.
#include "deepseek41/serve/ds41_cohort.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_lane_store.hpp"

#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ds = strix::deepseek41::serve;
using strix::serve::CohortDecoder;
using strix::serve::CohortLaneStore;
using strix::serve::CohortRequest;
using strix::serve::CohortResult;
using strix::serve::CohortRetention;
using Rows = std::vector<std::uint32_t>;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

constexpr std::uint32_t kVocab = 11;

// The greedy pick after a context: depends on the last two ids, so continuations repeat (context drafts land).
std::uint32_t next_id(const Rows& c) {
    const std::uint64_t a = c.empty() ? 0U : c.back();
    const std::uint64_t b = c.size() >= 2U ? c[c.size() - 2U] : 0U;
    return static_cast<std::uint32_t>((a * 3U + b * 5U + 1U) % kVocab);
}

Rows solo(const Rows& prompt, std::uint32_t max_tokens) {
    Rows c = prompt, out;
    out.push_back(next_id(c));
    while (out.size() < max_tokens) {
        c.push_back(out.back());
        out.push_back(next_id(c));
    }
    return out;
}

struct FakeOps {
    explicit FakeOps(std::uint32_t slots) : ctx(slots), reserved(slots, false) {}
    std::vector<Rows> ctx;
    std::vector<bool> reserved;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> last;  // the last step's segments: slot, rows
    Rows ids;
    std::uint64_t steps = 0, window_steps = 0, commits = 0, prefill_rows = 0, captures = 0, restores = 0;
    std::uint64_t group_passes = 0, group_members = 0;
    bool refuse = false;

    void reserve(std::uint32_t slot) {
        ctx.at(slot).clear();
        reserved.at(slot) = true;
    }
    void release(std::uint32_t slot) {
        ctx.at(slot).clear();
        reserved.at(slot) = false;
    }
    std::span<const std::uint32_t> step(std::span<const ds::CohortRow> rows) {
        last.clear();
        ids.clear();
        bool window = false;
        for (const auto& r : rows) {
            check(reserved.at(r.slot), "step row of a reserved slot");
            if (!last.empty() && last.back().first == r.slot) {
                ++last.back().second;
                window = true;
            } else {
                for (const auto& s : last) check(s.first != r.slot, "a slot's rows are one segment");
                last.emplace_back(r.slot, 1U);
            }
            check(last.back().second <= 8U, "a segment holds at most the window rows");
            ctx[r.slot].push_back(r.token);
            ids.push_back(next_id(ctx[r.slot]));
        }
        check(rows.size() <= 16U, "a step holds at most the row limit");
        ++steps;
        window_steps += window ? 1U : 0U;
        return ids;
    }
    void commit(std::uint32_t slot, std::uint32_t kept) {
        bool found = false;
        for (const auto& s : last)
            if (s.first == slot) {
                found = true;
                check(kept >= 1U && kept < s.second, "commit keeps 1..R-1 rows (R kept needs no call)");
                ctx[slot].resize(ctx[slot].size() - (s.second - kept));
            }
        check(found, "commit of a slot of the last step");
        ++commits;
    }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t at) {
        check(reserved.at(slot) && ctx[slot].size() == at, "prefill continues the slot's state");
        ctx[slot].insert(ctx[slot].end(), tokens.begin(), tokens.end());
        prefill_rows += tokens.size();
        return next_id(ctx[slot]);
    }
    std::uint32_t route_class(std::uint64_t) const { return 0U; }
    void prefill_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                       std::span<std::uint32_t> firsts) {
        check(slots.size() >= 2U && prompts.size() == slots.size() && firsts.size() == slots.size(), "a group of 2+ members");
        for (std::size_t i = 0; i < slots.size(); ++i) {
            check(reserved.at(slots[i]) && ctx[slots[i]].empty(), "a group member starts in a fresh reserved slot");
            ctx[slots[i]].assign(prompts[i].begin(), prompts[i].end());
            prefill_rows += prompts[i].size();
            firsts[i] = next_id(ctx[slots[i]]);
        }
        ++group_passes;
        group_members += slots.size();
    }
    strix::session::RankState capture(std::uint32_t slot) {
        ++captures;
        auto copy = std::make_shared<const Rows>(ctx.at(slot));
        return {copy, copy->size() * 4U};
    }
    bool restore(std::uint32_t slot, const strix::session::RankState& state, std::uint64_t rows) {
        check(reserved.at(slot) && ctx[slot].empty(), "restore into a fresh reserved slot");
        if (refuse) return false;
        const auto& kept = *static_cast<const Rows*>(state.owner.get());
        check(kept.size() == rows, "the state holds the restored rows");
        ctx[slot] = kept;
        ++restores;
        return true;
    }
};

ds::CohortDecoderConfig config(std::uint32_t slots, std::uint32_t max_draft) {
    ds::CohortDecoderConfig c;
    c.slots = slots;
    c.capacity = 4096;
    c.row_limit = 16;
    c.window_rows = 8;
    c.max_draft = max_draft;
    return c;
}

CohortRequest request(std::uint64_t id, Rows prompt, std::uint32_t max_tokens) {
    CohortRequest r;
    r.id = id;
    r.prompt = std::move(prompt);
    r.max_tokens = max_tokens;
    return r;
}

Rows prompt_of(std::uint32_t n, std::uint32_t seed) {
    Rows p;
    for (std::uint32_t k = 0; k < n; ++k) p.push_back((k * 7U + seed * 3U + 1U) % kVocab);
    return p;
}

void test_concurrent(std::uint32_t max_draft) {
    const std::string name = "concurrent lanes (max_draft " + std::to_string(max_draft) + ")";
    FakeOps ops(4);
    const auto cfg = config(4, max_draft);
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortDecoder dec(*backend, ds::ds41_cohort_scheduling(cfg));
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 7; ++i) reqs.push_back(request(10U + i, prompt_of(5U + i * 9U, i), 20U + i * 7U));
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), name + ": every request finished");
    for (const auto& r : res)
        for (const auto& q : reqs)
            if (q.id == r.id)
                check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
                      name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
    if (max_draft != 0U) {
        check(ops.window_steps > 0U, name + ": draft windows verified inside the step");
        check(ops.commits > 0U, name + ": rejected draft rows rolled back by commit");
    } else {
        check(ops.window_steps == 0U && ops.commits == 0U, name + ": plain rows only");
    }
}

void test_group() {
    const std::string name = "grouped short prompts";
    FakeOps ops(4);
    auto cfg = config(4, 7);
    cfg.group.members = 4;
    cfg.group.rows = 256;
    cfg.group.member_rows = 64;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortDecoder dec(*backend, ds::ds41_cohort_scheduling(cfg));
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 6; ++i) reqs.push_back(request(40U + i, prompt_of(12U + i * 5U, i + 3U), 18U + i * 3U));
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), name + ": every request finished");
    for (const auto& r : res)
        for (const auto& q : reqs)
            if (q.id == r.id)
                check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
                      name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
    check(ops.group_passes > 0U && ops.group_members >= 2U * ops.group_passes, name + ": the burst ran grouped passes");
    // without a group capacity the same burst runs solo prompts only
    FakeOps solo_ops(4);
    auto solo_cfg = config(4, 7);
    auto solo_backend = ds::make_ds41_cohort(solo_ops, solo_cfg);
    CohortDecoder solo_dec(*solo_backend, ds::ds41_cohort_scheduling(solo_cfg));
    for (const auto& r : reqs) solo_dec.submit(r);
    solo_dec.run();
    check(solo_dec.take_finished().size() == reqs.size() && solo_ops.group_passes == 0U, name + ": no capacity, no groups");
}

CohortRetention retention() {
    CohortRetention ret;
    ret.identity = {"deepseek-v4.1-fake", "exact", "ds41-attention-state-v1", 1};
    ret.policy.max_entries = 8;
    ret.policy.max_bytes = 1U << 20;
    return ret;
}

CohortResult run_one(CohortDecoder& dec, CohortRequest r) {
    const auto id = r.id;
    dec.submit(std::move(r));
    dec.run();
    for (auto& res : dec.take_finished())
        if (res.id == id) return res;
    throw std::runtime_error("request did not finish");
}

void test_home() {
    const std::string name = "shared KV home";
    FakeOps ops(2);
    const auto cfg = config(2, 7);
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto sched = ds::ds41_cohort_scheduling(cfg);
    sched.lane_home = &home;
    CohortDecoder dec(*backend, sched);
    const auto p = prompt_of(40, 3);
    const auto a = run_one(dec, request(1, p, 9));
    check(a.error.empty() && a.ids == solo(p, 9) && a.restored == 0, name + ": first request == solo, cold");
    Rows next = p;
    next.insert(next.end(), a.ids.begin(), a.ids.end());
    for (std::uint32_t k = 0; k < 6; ++k) next.push_back((k * 4U + 2U) % kVocab);
    const auto before = ops.prefill_rows;
    const auto b = run_one(dec, request(2, next, 11));
    check(b.error.empty() && b.ids == solo(next, 11), name + ": restored follow-up == solo");
    check(b.restored == p.size() + a.ids.size() - 1U, name + ": prompt + reply restored (" + std::to_string(b.restored) + ")");
    check(ops.prefill_rows - before == next.size() - b.restored,
          name + ": only the new rows were prefilled (" + std::to_string(ops.prefill_rows - before) + ")");
    check(ops.restores == 1U && ops.captures >= 2U, name + ": one install, checkpoints captured");
    ops.refuse = true;
    const auto c = run_one(dec, request(3, next, 11));
    check(c.error.empty() && c.restored == 0 && c.ids == b.ids, name + ": refused install runs cold, same ids");
    ops.refuse = false;
}

// A burst of requests with the same long prompt (edit C8): the first lane reads it and hands the home a checkpoint at
// the last shared block boundary; the others wait at admission, then restore that checkpoint and read only the rest.
void test_burst_prefix(bool on) {
    const std::string name = std::string("burst prefix sharing ") + (on ? "on" : "off");
    FakeOps ops(4);
    auto cfg = config(4, 7);
    cfg.prefix_block = on ? 64U : 0U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto sched = ds::ds41_cohort_scheduling(cfg);
    sched.lane_home = &home;
    CohortDecoder dec(*backend, sched);
    const auto doc = prompt_of(300, 5);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 4; ++i) {
        Rows p = doc;
        if (i == 3U) p.push_back(9U);  // one prompt longer by a row: it shares the same boundary
        reqs.push_back(request(70U + i, p, 12U + i));
    }
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    const auto res = dec.take_finished();
    check(res.size() == reqs.size(), name + ": every request finished");
    std::uint64_t restored = 0;
    for (const auto& r : res)
        for (const auto& q : reqs)
            if (q.id == r.id) {
                check(r.error.empty() && r.ids == solo(q.prompt, static_cast<std::uint32_t>(q.max_tokens)),
                      name + ": ids == solo for " + std::to_string(r.id) + (r.error.empty() ? "" : " (" + r.error + ")"));
                restored += r.restored;
            }
    if (on) {
        check(restored == 3U * 256U, name + ": three lanes restored the 256-row boundary (" + std::to_string(restored) + ")");
        check(dec.burst_prefix_waits() >= 1U && dec.burst_prefix_checkpoints() == 1U,
              name + ": waits, one boundary checkpoint (" + std::to_string(dec.burst_prefix_waits()) + ", " +
                  std::to_string(dec.burst_prefix_checkpoints()) + ")");
        check(ops.prefill_rows == 300U + 3U * 44U + 1U, name + ": the shared rows were read once (" +
              std::to_string(ops.prefill_rows) + ")");
    } else {
        check(restored == 0U && dec.burst_prefix_waits() == 0U, name + ": every lane reads its whole prompt");
    }
}

void test_group_preserves_prefix_checkpoint() {
    FakeOps ops(4);
    auto cfg = config(4, 0);
    cfg.prefix_block = 8U;
    cfg.group.members = 4U;
    cfg.group.rows = 256U;
    cfg.group.member_rows = 64U;
    auto backend = ds::make_ds41_cohort(ops, cfg);
    CohortLaneStore home(*backend, retention());
    auto sched = ds::ds41_cohort_scheduling(cfg);
    sched.lane_home = &home;
    const auto shared = prompt_of(17, 5);
    const std::vector<CohortRequest> requests = {
        request(0, shared, 8), request(1, shared, 9), request(2, prompt_of(15, 2), 10)};
    CohortDecoder dec(*backend, sched);
    for (const auto& r : requests) dec.submit(r);
    dec.run();
    const auto results = dec.take_finished();
    check(results.size() == requests.size(), "checkpoint and group: every request finished");
    check(dec.burst_prefix_checkpoints() == 1U, "checkpoint and group: the whole-prompt group does not skip the checkpoint");
    for (const auto& r : results) {
        const auto& expected = requests.at(r.id);
        check(r.error.empty() && r.ids == solo(expected.prompt, static_cast<std::uint32_t>(expected.max_tokens)),
              "checkpoint and group: ids == solo");
        if (r.id == 1U) check(r.restored == 16U, "checkpoint and group: the waiter restores the shared rows");
    }
}

void test_capture_position() {
    FakeOps ops(1);
    const auto cfg = config(1, 0);
    ds::Ds41CohortDecoder<FakeOps> d(ops, cfg);
    const auto p = prompt_of(6, 1);
    (void)d.prefill_slot_first(0, p, true);
    bool refused = false;
    try {
        (void)d.capture_slot_state(0, 4, strix::serve::CohortBackend::LaneStatePurpose::prompt);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a capture away from the slot's position is refused");
    const auto st = d.capture_slot_state(0, 6, strix::serve::CohortBackend::LaneStatePurpose::prompt);
    check(st.owner != nullptr && ops.captures == 1U, "a capture at the slot's position");
    bool late = false;
    try {
        ds::Ds41CohortDecoder<FakeOps> bad(ops, ds::CohortDecoderConfig{1, 64, 16, 8, 8});
    } catch (const std::invalid_argument&) {
        late = true;
    }
    check(late, "max_draft + 1 above the window rows is refused");
}

}  // namespace

int main() {
    test_concurrent(0);
    test_group();
    test_concurrent(7);
    test_home();
    test_burst_prefix(true);
    test_burst_prefix(false);
    test_group_preserves_prefix_checkpoint();
    test_capture_position();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "deepseek41 cohort tests: PASS\n";
    return 0;
}

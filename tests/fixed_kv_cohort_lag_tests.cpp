// FixedKvCohort lagged staging (STRIX_SPEC_LAGGED_COMMIT): resident round N+1 staged on the lag slot of each lane's
// depth-2 ring over the uncommitted round N. Invariant: for random windows and keeps, the lagged order (verify N,
// verify N+1 lagged, commit N, commit N+1; or abort N+1 then commit N; or discard both) leaves every slot's committed
// rows bitwise equal to the synchronous order (verify N, commit N, verify N+1, commit N+1), and the scores of every
// lagged lane that survives its head equal the synchronous ones. A lane whose head keeps fewer than all its rows has
// its lagged window restored and may only keep zero rows of it.
#include "strix/serve/fixed_kv_cohort.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using strix::serve::CohortGroup;
using strix::serve::FixedKvCohort;
using strix::serve::SlotRows;

namespace {

struct Rng {
    std::mt19937 engine;
    explicit Rng(unsigned seed) : engine(seed) {}
    std::uint32_t operator()() { return static_cast<std::uint32_t>(engine()); }
};

int failures = 0;

void check(bool value, const std::string& label) {
    if (!value) {
        std::fprintf(stderr, "FAIL %s\n", label.c_str());
        ++failures;
    }
}

// Per slot: committed rows, a staged head and a lagged window over the head's full-acceptance frontier.
struct RingDecoder {
    struct Slot {
        std::vector<std::uint32_t> history;
        std::optional<std::vector<std::uint32_t>> head, lag;
        // Device-positioned mode: the head's device keep and top, and the lagged window's ids (the caller's buffer, as
        // the device fills its placeholder there), top and keep, rewritten by a repair.
        std::uint32_t head_keep = 0U;
        std::vector<std::uint32_t> head_top, lag_top;
        std::uint32_t lag_keep = 0U;
        std::span<std::uint32_t> lag_ids;
    };
    bool positioned = false;
    std::uint32_t repairs = 0, drops = 0;
    std::vector<Slot> slots;
    std::uint32_t promotions = 0, restores = 0, aborts = 0;
    bool fail_lag = false;

    static std::uint32_t model(const std::vector<std::uint32_t>& h) {
        std::uint32_t x = static_cast<std::uint32_t>(h.size()) * 2654435761U;
        for (const auto t : h) x = (x ^ t) * 16777619U;
        return x % 3U;  // a small vocabulary: drafts hit often
    }
    void allocate_slots(std::uint32_t lanes) { slots.assign(lanes, {}); }
    void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        auto& s = slots.at(lane);
        if (s.head || s.lag) throw std::logic_error("prefill over a staged window");
        if (first) s.history.clear();
        s.history.insert(s.history.end(), tokens.begin(), tokens.end());
    }
    void decode_slots(std::span<const std::uint32_t>, std::span<const std::uint32_t>, std::span<std::uint32_t>) {
        throw std::logic_error("no one-row pass in this test");
    }
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return 16U; }
    [[nodiscard]] std::uint32_t max_slot_window() const { return 4U; }
    void stage_slot_rows(std::span<const SlotRows>, std::span<const std::uint32_t>, std::span<std::uint32_t>) {
        throw std::logic_error("only resident rounds in this test");
    }
    void stage_slot_rows(std::span<const SlotRows>, std::span<const std::uint32_t>, std::span<std::uint32_t>, bool,
                         std::span<const std::span<const std::uint32_t>>, std::span<std::uint32_t>) {
        throw std::logic_error("only resident rounds in this test");
    }
    void stage(std::span<const SlotRows> lanes, std::span<std::uint32_t> ids, std::span<std::uint32_t> top,
               std::span<std::uint32_t> keep, std::span<std::uint32_t> usable, bool lag) {
        if (lag && fail_lag) throw std::runtime_error("injected lagged stage failure");
        std::size_t at = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            auto& s = slots.at(lanes[i].slot);
            if (lag ? (!s.head || s.lag) : (s.head.has_value())) throw std::logic_error("bad ring stage");
            auto h = s.history;
            if (lag) h.insert(h.end(), s.head->begin(), s.head->end());
            std::uint32_t accepted = 1U;
            bool hit = true;
            for (std::uint32_t r = 0; r < lanes[i].rows; ++r) {
                h.push_back(ids[at + r]);
                top[at + r] = model(h);
                if (r + 1U < lanes[i].rows) {
                    hit = hit && ids[at + r + 1U] == top[at + r];
                    if (hit) ++accepted;
                }
            }
            keep[i] = accepted;
            usable[i] = lanes[i].rows;
            const auto tops = top.subspan(at, lanes[i].rows);
            if (lag) {
                s.lag_top.assign(tops.begin(), tops.end());
                s.lag_keep = accepted;
                s.lag_ids = ids.subspan(at, lanes[i].rows);
            } else {
                s.head_top.assign(tops.begin(), tops.end());
                s.head_keep = accepted;
            }
            (lag ? s.lag : s.head).emplace(ids.begin() + static_cast<std::ptrdiff_t>(at),
                                          ids.begin() + static_cast<std::ptrdiff_t>(at + lanes[i].rows));
            at += lanes[i].rows;
        }
    }
    void stage_resident_slot_rows(std::span<const SlotRows> lanes, std::span<std::uint32_t> ids,
                                  std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>>,
                                  std::span<std::uint32_t> keep, std::span<std::uint32_t> usable) {
        stage(lanes, ids, top, keep, usable, false);
    }
    void stage_resident_slot_rows(std::span<const SlotRows> lanes, std::span<std::uint32_t> ids,
                                  std::span<std::uint32_t> top, std::span<const std::span<const std::uint32_t>>,
                                  std::span<std::uint32_t> keep, std::span<std::uint32_t> usable, bool lag) {
        stage(lanes, ids, top, keep, usable, lag);
    }
    void commit_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep) {
        std::size_t at = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            auto& s = slots.at(lanes[i].slot);
            if (!s.head || s.head->size() != lanes[i].rows || keep[i] > lanes[i].rows ||
                !std::equal(s.head->begin(), s.head->end(), tokens.begin() + static_cast<std::ptrdiff_t>(at)))
                throw std::logic_error("bad ring commit");
            s.history.insert(s.history.end(), s.head->begin(), s.head->begin() + keep[i]);
            s.head.reset();
            if (s.lag) {
                if (keep[i] == lanes[i].rows) {
                    s.head = std::move(s.lag);
                    ++promotions;
                } else if (positioned && keep[i] == s.head_keep && keep[i] != 0U) {
                    // The device ran N+1 from its own keep: the window re-runs at committed + keep with the
                    // placeholder id filled by the head's pick at keep - 1, bitwise its synchronous stage there.
                    s.lag_ids[0] = s.head_top[keep[i] - 1U];
                    const auto rows = static_cast<std::uint32_t>(s.lag_ids.size());
                    auto h = s.history;
                    std::uint32_t accepted = 1U;
                    bool hit = true;
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        h.push_back(s.lag_ids[r]);
                        s.lag_top[r] = model(h);
                        if (r + 1U < rows) {
                            hit = hit && s.lag_ids[r + 1U] == s.lag_top[r];
                            if (hit) ++accepted;
                        }
                    }
                    s.lag_keep = accepted;
                    s.head.emplace(s.lag_ids.begin(), s.lag_ids.end());
                    ++repairs;
                } else {
                    if (positioned) ++drops;
                    ++restores;
                }
                s.lag.reset();
            }
            at += lanes[i].rows;
        }
    }
    [[nodiscard]] bool slot_lag_kept(std::uint32_t slot) const { return slots.at(slot).head.has_value(); }
    void abort_lagged_slot_rows(std::span<const SlotRows> lanes) {
        for (const auto& lane : lanes) {
            auto& s = slots.at(lane.slot);
            if (!s.head || !s.lag) throw std::logic_error("bad lagged abort");
            s.lag.reset();
            ++aborts;
        }
    }
};

using Cohort = FixedKvCohort<RingDecoder>;
constexpr std::uint32_t kLanes = 3U;

struct Round {
    std::vector<CohortGroup> groups;
    std::vector<std::uint32_t> tokens;
};

Round make_round(Rng& rng) {
    Round r;
    for (std::uint32_t lane = 0; lane < kLanes; ++lane) {
        CohortGroup g;
        g.lane = lane;
        g.rows = 1U + rng() % 4U;
        g.reads_scores = false;
        g.offset = static_cast<std::uint32_t>(r.tokens.size());
        for (std::uint32_t k = 0; k < g.rows; ++k) r.tokens.push_back(rng() % 3U);
        r.groups.push_back(g);
    }
    return r;
}

struct Verified {
    std::vector<std::uint32_t> top, keep;
};

Verified verify(Cohort& cohort, Round r) {
    Verified v;
    v.top.assign(r.tokens.size(), 0U);
    v.keep.assign(r.groups.size(), 0U);
    std::vector<std::uint32_t> usable(r.groups.size(), 0U);
    std::vector<std::span<const std::uint32_t>> stops(r.groups.size());
    cohort.verify_resident_greedy(r.groups, r.tokens, v.top, stops, v.keep, usable);
    return v;
}

std::unique_ptr<Cohort> make(RingDecoder*& raw, bool positioned = false) {
    auto decoder = std::make_unique<RingDecoder>();
    decoder->positioned = positioned;
    raw = decoder.get();
    auto cohort = std::make_unique<Cohort>(std::move(decoder), 4096U, 16U, kLanes);
    for (std::uint32_t lane = 0; lane < kLanes; ++lane) {
        const std::vector<std::uint32_t> prompt{lane, 1U, 2U};
        cohort->prefill(lane, prompt, true);
    }
    return cohort;
}

// keep chosen by the host: the device keep, sometimes cut short (a stop, max tokens or an ended lane).
std::vector<std::uint32_t> host_keep(const Verified& v, Rng& rng) {
    auto keep = v.keep;
    for (auto& k : keep)
        if (rng() % 3U == 0U) k = static_cast<std::uint32_t>(rng() % (k + 1U));
    return keep;
}

void run(unsigned seed) {
    Rng rng(seed);
    RingDecoder* sync_raw = nullptr;
    RingDecoder* lag_raw = nullptr;
    auto sync = make(sync_raw);
    auto lag = make(lag_raw);
    const std::string tag = "seed " + std::to_string(seed) + ": ";
    for (int step = 0; step < 40; ++step) {
        const auto n = make_round(rng);
        const auto next = make_round(rng);
        const unsigned mode = rng() % 4U;  // 0,1: commit both; 2: abort N+1; 3: discard both
        const auto vs = verify(*sync, n);
        const auto vl = verify(*lag, n);
        check(vs.top == vl.top && vs.keep == vl.keep, tag + "round N scores");
        const auto lagged = verify(*lag, next);
        check(lag->lagged_round_staged(), tag + "round N+1 staged on the lag slot");
        const auto keep_n = host_keep(vs, rng);
        if (mode == 3U) {
            lag->discard_verify();
            sync->discard_verify();
            check(!lag->lagged_round_staged(), tag + "discard drops both rounds");
        } else if (mode == 2U) {
            lag->abort_lagged();
            lag->commit_or_abort(keep_n);
            sync->commit_or_abort(keep_n);
        } else {
            lag->commit_or_abort(keep_n);
            sync->commit_or_abort(keep_n);
            const auto vs2 = verify(*sync, next);
            auto keep_next = host_keep(vs2, rng);
            std::size_t at = 0;
            for (std::size_t i = 0; i < next.groups.size(); ++i) {
                const bool survives = keep_n[i] == n.groups[i].rows;
                if (survives) {
                    for (std::uint32_t r = 0; r < next.groups[i].rows; ++r)
                        check(lagged.top[at + r] == vs2.top[at + r], tag + "lagged scores == synchronous");
                    check(lagged.keep[i] == vs2.keep[i], tag + "lagged device keep == synchronous");
                } else {
                    keep_next[i] = 0U;  // the host cancels the overrun of a lane cut inside round N
                }
                at += next.groups[i].rows;
            }
            if (std::ranges::any_of(keep_next, [](std::uint32_t k) { return k != 0U; }) && rng() % 5U == 0U) {
                // A restored lagged window may not keep rows.
                bool refused = false;
                auto bad = keep_next;
                for (std::size_t i = 0; i < bad.size(); ++i)
                    if (keep_n[i] != n.groups[i].rows) bad[i] = 1U;
                if (bad != keep_next) {
                    try {
                        lag->commit_or_abort(bad);
                    } catch (const std::logic_error&) {
                        refused = true;
                    }
                    check(refused, tag + "restored lagged window keeping rows refused");
                    // The refused commit left the round pending with its restored lanes forgotten: discard it.
                    lag->discard_verify();
                    sync->discard_verify();
                    continue;
                }
            }
            lag->commit_or_abort(keep_next);
            sync->commit_or_abort(keep_next);
        }
        for (std::uint32_t s = 0; s < kLanes; ++s) {
            check(lag_raw->slots[s].history == sync_raw->slots[s].history, tag + "committed rows bitwise equal");
            check(!lag_raw->slots[s].head && !lag_raw->slots[s].lag && !sync_raw->slots[s].head,
                  tag + "nothing left staged");
        }
        if (failures != 0) return;
    }
    check(lag_raw->promotions != 0U && lag_raw->restores != 0U && lag_raw->aborts != 0U, tag + "every ring path ran");
}

// Device-positioned lag: N+1 logically starts at committed + device keep_N. A lane whose head keeps its device keep
// (full or partial) has its lagged window repaired there and commits any prefix of it; the committed rows, the ids
// and the lagged scores equal the synchronous order with the same window staged at committed + keep_N. Only a lane
// cut by the host below its device keep (EOS, max tokens, an ended lane) drops its window (keep 0).
void run_positioned(unsigned seed) {
    Rng rng(seed);
    RingDecoder* sync_raw = nullptr;
    RingDecoder* lag_raw = nullptr;
    auto sync = make(sync_raw);
    auto lag = make(lag_raw, true);
    const std::string tag = "positioned seed " + std::to_string(seed) + ": ";
    for (int step = 0; step < 40; ++step) {
        const auto n = make_round(rng);
        auto next = make_round(rng);
        const auto vs = verify(*sync, n);
        const auto vl = verify(*lag, n);
        check(vs.top == vl.top && vs.keep == vl.keep, tag + "round N scores");
        (void)verify(*lag, next);
        check(lag->lagged_round_staged(), tag + "round N+1 staged on the lag slot");
        auto keep_n = vs.keep;  // the host commits the device keep; one in four lanes is cut by the host
        for (auto& k : keep_n)
            if (rng() % 4U == 0U) k = static_cast<std::uint32_t>(rng() % (k + 1U));
        if (rng() % 8U == 0U) {
            lag->abort_lagged();
            lag->commit_or_abort(keep_n);
            sync->commit_or_abort(keep_n);
        } else {
            lag->commit_or_abort(keep_n);
            sync->commit_or_abort(keep_n);
            std::size_t at = 0, at_n = 0;
            std::vector<bool> kept(kLanes, false);
            for (std::size_t i = 0; i < next.groups.size(); ++i) {
                kept[i] = keep_n[i] == vs.keep[i] && keep_n[i] != 0U;
                check(lag_raw->slot_lag_kept(next.groups[i].lane) == kept[i], tag + "window kept iff no host cut");
                if (kept[i] && keep_n[i] != n.groups[i].rows) next.tokens[at] = vs.top[at_n + keep_n[i] - 1U];
                at += next.groups[i].rows;
                at_n += n.groups[i].rows;
            }
            const auto vs2 = verify(*sync, next);
            auto keep_next = vs2.keep;
            at = 0;
            for (std::size_t i = 0; i < next.groups.size(); ++i) {
                const auto& slot = lag_raw->slots[next.groups[i].lane];
                if (kept[i]) {
                    check(std::equal(slot.lag_top.begin(), slot.lag_top.end(), vs2.top.begin() +
                                     static_cast<std::ptrdiff_t>(at)), tag + "repaired scores == synchronous");
                    check(slot.lag_keep == vs2.keep[i], tag + "repaired device keep == synchronous");
                    if (rng() % 3U == 0U) keep_next[i] = static_cast<std::uint32_t>(rng() % (keep_next[i] + 1U));
                } else {
                    keep_next[i] = 0U;
                }
                at += next.groups[i].rows;
            }
            lag->commit_or_abort(keep_next);
            sync->commit_or_abort(keep_next);
        }
        for (std::uint32_t s = 0; s < kLanes; ++s) {
            check(lag_raw->slots[s].history == sync_raw->slots[s].history, tag + "committed rows bitwise equal");
            check(!lag_raw->slots[s].head && !lag_raw->slots[s].lag && !sync_raw->slots[s].head,
                  tag + "nothing left staged");
        }
        if (failures != 0) return;
    }
    check(lag_raw->promotions != 0U && lag_raw->repairs != 0U && lag_raw->drops != 0U, tag + "every ring path ran");
}

// Round N+1 that does not match the pending round N (other lane order, a score reader) or whose lagged stage throws:
// N stays pending and committable, no lag slot is left dirty, and the committed rows equal the synchronous order.
void refused_lagged_rounds() {
    for (unsigned form = 0; form < 3U; ++form) {
        const std::string tag = "refused lagged form " + std::to_string(form) + ": ";
        Rng rng(1000U + form);
        RingDecoder* sync_raw = nullptr;
        RingDecoder* lag_raw = nullptr;
        auto sync = make(sync_raw);
        auto lag = make(lag_raw);
        const auto n = make_round(rng);
        auto next = make_round(rng);
        if (form == 0U) std::swap(next.groups[0].lane, next.groups[1].lane);
        if (form == 1U) next.groups[2].reads_scores = true;
        if (form == 2U) lag_raw->fail_lag = true;
        const auto vs = verify(*sync, n);
        const auto vl = verify(*lag, n);
        bool thrown = false;
        try {
            (void)verify(*lag, next);
        } catch (const std::exception&) {
            thrown = true;
        }
        check(thrown, tag + "refused");
        check(!lag->lagged_round_staged(), tag + "no lagged round");
        for (std::uint32_t s = 0; s < kLanes; ++s)
            check(lag_raw->slots[s].head.has_value() && !lag_raw->slots[s].lag, tag + "head intact, lag slot clean");
        lag->commit_or_abort(vl.keep);
        sync->commit_or_abort(vs.keep);
        for (std::uint32_t s = 0; s < kLanes; ++s)
            check(lag_raw->slots[s].history == sync_raw->slots[s].history && !lag_raw->slots[s].head,
                  tag + "round N committed as synchronous");
    }
}

} // namespace

int main() {
#ifdef _WIN32
    _putenv_s("STRIX_SPEC_LAGGED_COMMIT", "1");
#else
    setenv("STRIX_SPEC_LAGGED_COMMIT", "1", 1);
#endif
    for (unsigned seed = 1; seed <= 64U && failures == 0; ++seed) run(seed);
    for (unsigned seed = 1; seed <= 64U && failures == 0; ++seed) run_positioned(seed);
    if (failures == 0) refused_lagged_rounds();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("fixed_kv_cohort_lag_tests: ok");
    return 0;
}

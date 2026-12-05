// Simulation of the lagged speculative commit (strix/serve/spec_lagged_commit.hpp): the committed token streams of
// the lagged slot/commit state machine equal the synchronous path bitwise over many random rounds, including stops
// mid-window, max-tokens, admit/evict and the lag-bound flush, and the steady state takes no blocking fence wait.
#include "strix/serve/spec_lagged_commit.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <optional>
#include <vector>

namespace {

using strix::serve::LagBlock;
using strix::serve::LaggedCommitGate;
using strix::serve::LagRoundView;

int failures = 0;

void expect(bool ok, const char* what, unsigned seed) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL seed=%u %s\n", seed, what);
    }
}

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33U;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33U;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33U);
}

struct Scenario {
    unsigned seed = 0U, window = 4U, rounds = 400U, bound = 16U;
    bool stops = true, rollback = true, churn = true;
    unsigned max_tokens_lo = 20U, max_tokens_hi = 200U;
};

struct Request {
    unsigned id = 0U, max_tokens = 0U;
};

// Target model: the token at a position and the accepted draft length depend only on the committed prefix.
struct Model {
    unsigned seed, window;
    bool stops;
    [[nodiscard]] unsigned token(unsigned request, unsigned position) const {
        return static_cast<unsigned>(mix((std::uint64_t{seed} << 40U) ^ (std::uint64_t{request} << 20U) ^ position) %
                                     1000U);
    }
    [[nodiscard]] bool stop(unsigned id) const { return stops && id < 7U; }  // ~0.7 % per token
    [[nodiscard]] unsigned accepted(unsigned request, unsigned position) const {
        return static_cast<unsigned>(mix(~(std::uint64_t{request} << 24U) ^ position ^ seed) % window);
    }
};

struct Lane {
    Request request;
    std::vector<unsigned> committed;
    bool done = false;
};

// Admit/evict schedule keyed by the host step: the same in both paths.
struct Event {
    bool admit = false;
    unsigned slot = 0U;
    Request request;
};

std::map<unsigned, std::vector<Event>> schedule(const Scenario& s, unsigned lanes, unsigned& next_id) {
    std::map<unsigned, std::vector<Event>> events;
    if (!s.churn) return events;
    for (unsigned step = 3U; step < s.rounds; step += 1U + static_cast<unsigned>(mix(step ^ s.seed) % 23U)) {
        const auto slot = static_cast<unsigned>(mix(step * 7U + s.seed) % lanes);
        const bool admit = (mix(step + 99U * s.seed) & 1U) != 0U;
        const auto budget = s.max_tokens_lo +
            static_cast<unsigned>(mix(step * 13U ^ s.seed) % (s.max_tokens_hi - s.max_tokens_lo + 1U));
        events[step].push_back({admit, slot, {next_id++, budget}});
    }
    return events;
}

void apply(std::vector<Lane>& lanes, std::vector<std::vector<unsigned>>& out, const Event& e) {
    auto& lane = lanes[e.slot];
    if (!lane.committed.empty() || lane.request.id != 0U) out.push_back(lane.committed);  // evicted or replaced
    if (e.admit) {
        lane = Lane{e.request, {}, false};
    } else {
        lane = Lane{};
        lane.done = true;
    }
}

// Host commit of one lane window: keeps tokens up to the first stop or the budget end.
void commit_window(const Model& m, Lane& lane, const std::vector<unsigned>& window) {
    for (const auto id : window) {
        if (lane.done) return;
        lane.committed.push_back(id);
        if (m.stop(id) || lane.committed.size() >= lane.request.max_tokens) lane.done = true;
    }
}

std::vector<unsigned> device_window(const Model& m, const Request& r, unsigned position) {
    std::vector<unsigned> w;
    const auto keep = m.accepted(r.id, position) + 1U;  // accepted drafts + bonus
    for (unsigned i = 0; i < keep; ++i) w.push_back(m.token(r.id, position + i));
    return w;
}

std::vector<Lane> initial(const Scenario& s, unsigned count, unsigned& next_id) {
    std::vector<Lane> lanes(count);
    for (unsigned i = 0; i < count; ++i)
        lanes[i] = Lane{{next_id++, s.max_tokens_lo + static_cast<unsigned>(mix(i ^ s.seed) % (s.max_tokens_hi -
                                                                                               s.max_tokens_lo + 1U))},
                        {}, false};
    return lanes;
}

std::vector<std::vector<unsigned>> finish(std::vector<Lane>& lanes, std::vector<std::vector<unsigned>> out) {
    for (auto& lane : lanes)
        if (lane.request.id != 0U) out.push_back(lane.committed);
    return out;
}

std::vector<std::vector<unsigned>> run_sync(const Scenario& s, unsigned count) {
    const Model m{s.seed, s.window, s.stops};
    unsigned next_id = 1U;
    auto lanes = initial(s, count, next_id);
    auto events = schedule(s, count, next_id);
    std::vector<std::vector<unsigned>> out;
    for (unsigned step = 0; step < s.rounds; ++step) {
        if (auto it = events.find(step); it != events.end())
            for (const auto& e : it->second) apply(lanes, out, e);
        for (auto& lane : lanes) {
            if (lane.done) continue;
            const auto w = device_window(m, lane.request, static_cast<unsigned>(lane.committed.size()));
            commit_window(m, lane, w);
        }
    }
    return finish(lanes, out);
}

struct LagResult {
    std::vector<std::vector<unsigned>> streams;
    std::uint64_t rounds = 0U, fence_waits = 0U, aborts = 0U;
    std::map<LagBlock, unsigned> blocks;
};

// Lagged path: the device advances each live lane by its own accept decision (device-resident inputs), the host reads
// a round only after the next one is enqueued unless the gate blocks; an overrun window of a lane the host finds
// finished is cancelled (keep 0) when the backend rolls back.
LagResult run_lagged(const Scenario& s, unsigned count) {
    const Model m{s.seed, s.window, s.stops};
    unsigned next_id = 1U;
    auto lanes = initial(s, count, next_id);
    auto events = schedule(s, count, next_id);
    LagResult result;
    LaggedCommitGate gate(true, s.bound);
    struct Round {
        std::vector<std::optional<std::vector<unsigned>>> windows;
    };
    std::array<Round, LaggedCommitGate::kSlots> slots{};
    std::vector<unsigned> device_pos(count, 0U);
    std::vector<bool> device_live(count, true);
    const auto consume = [&](bool blocked) {
        auto& round = slots[gate.consumed(blocked)];
        for (unsigned i = 0; i < count; ++i) {
            if (!round.windows[i]) continue;
            if (lanes[i].done) {  // overrun past a host-detected stop: cancel the whole window
                ++result.aborts;
                device_live[i] = false;
                continue;
            }
            commit_window(m, lanes[i], *round.windows[i]);
            if (lanes[i].done) device_live[i] = false;
        }
    };
    for (unsigned step = 0; step < s.rounds; ++step) {
        const auto it = events.find(step);
        LagRoundView view;
        view.covered = true;
        view.membership_changes = it != events.end();
        view.stop_tokens = s.stops;
        view.rollback = s.rollback;
        view.window_rows = s.window;
        for (const auto& lane : lanes)
            if (!lane.done)
                view.min_tokens_left = std::min(view.min_tokens_left,
                    lane.request.max_tokens - static_cast<unsigned>(lane.committed.size()));
        if (gate.unread() != 0U) {
            const auto block = gate.decide(view);
            if (block != LagBlock::none) {
                ++result.blocks[block];
                while (gate.unread() != 0U) consume(true);
            }
        }
        if (view.membership_changes) {
            for (const auto& e : it->second) {
                apply(lanes, result.streams, e);
                device_live[e.slot] = e.admit;
                device_pos[e.slot] = 0U;
            }
        }
        // Enqueue: device-resident inputs only (device_pos advanced by the device's own prefix).
        auto& round = slots[gate.enqueued()];
        round.windows.assign(count, std::nullopt);
        for (unsigned i = 0; i < count; ++i) {
            if (!device_live[i] || lanes[i].request.id == 0U) continue;
            auto w = device_window(m, lanes[i].request, device_pos[i]);
            device_pos[i] += static_cast<unsigned>(w.size());
            round.windows[i] = std::move(w);
        }
        // Read the older round after the newer one is in flight: its fence has already passed (non-blocking).
        if (gate.unread() > 1U) consume(false);
    }
    while (gate.unread() != 0U) consume(true);
    result.rounds = gate.rounds();
    result.fence_waits = gate.fence_waits();
    result.streams = finish(lanes, result.streams);
    return result;
}

void check(const Scenario& s, unsigned count) {
    const auto sync = run_sync(s, count);
    const auto lag = run_lagged(s, count);
    expect(sync == lag.streams, "committed streams differ from the synchronous path", s.seed);
    if (!s.rollback) expect(lag.aborts == 0U, "overrun without a rollback contract", s.seed);
}

}  // namespace

int main() {
    std::uint64_t total_rounds = 0U, total_aborts = 0U;
    for (unsigned seed = 1U; seed <= 300U; ++seed) {
        Scenario s;
        s.seed = seed;
        s.window = 1U + seed % 8U;
        s.bound = 1U + seed % 32U;
        s.stops = seed % 3U != 0U;
        s.rollback = seed % 5U != 0U;
        s.churn = seed % 4U != 0U;
        s.max_tokens_lo = 1U + seed % 17U;
        check(s, 1U + seed % 9U);
        const auto lag = run_lagged(s, 1U + seed % 9U);
        total_rounds += lag.rounds;
        total_aborts += lag.aborts;
    }
    // Steady state: no stops reachable, no churn, budgets far away: only the lag-bound flush blocks.
    {
        Scenario s;
        s.seed = 77U;
        s.stops = false;
        s.churn = false;
        s.rounds = 2000U;
        s.bound = 1000000U;
        s.max_tokens_lo = s.max_tokens_hi = 1000000U;
        const auto lag = run_lagged(s, 8U);
        expect(run_sync(s, 8U) == lag.streams, "steady-state streams", s.seed);
        // Only the final drain blocks: 0 blocking waits per steady-state round.
        expect(lag.fence_waits == 1U, "steady state took blocking fence waits", s.seed);
        std::printf("steady rounds=%llu spec_fence_waits_per_round=%.4f\n",
                    static_cast<unsigned long long>(lag.rounds),
                    static_cast<double>(lag.fence_waits) / static_cast<double>(lag.rounds));
        s.bound = 50U;
        const auto bounded = run_lagged(s, 8U);
        expect(bounded.blocks.count(LagBlock::lag_bound) == 1U && bounded.blocks.at(LagBlock::lag_bound) == 2000U / 51U,
               "lag-bound flush cadence", s.seed);
    }
    // Stops reachable without a rollback contract: every round blocks (the documented fallback).
    {
        Scenario s;
        s.seed = 5U;
        s.rollback = false;
        s.churn = false;
        const auto lag = run_lagged(s, 4U);
        expect(lag.fence_waits == lag.rounds, "stop window without rollback must block", s.seed);
    }
    // Gate unit cases.
    {
        LaggedCommitGate off(false);
        LagRoundView v;
        v.covered = true;
        expect(off.decide(v) == LagBlock::uncovered, "switch off blocks", 0U);
        LaggedCommitGate gate(true, 4U);
        (void)gate.enqueued();
        v.window_rows = 4U;
        expect(gate.decide(v) == LagBlock::none, "lag allowed", 0U);
        v.min_tokens_left = 4U;
        expect(gate.decide(v) == LagBlock::max_tokens, "max tokens in window", 0U);
        v.min_tokens_left = ~0U;
        v.error = true;
        expect(gate.decide(v) == LagBlock::error, "error blocks", 0U);
        v.error = false;
        v.covered = false;
        expect(gate.decide(v) == LagBlock::uncovered, "uncovered blocks", 0U);
        (void)gate.enqueued();
        v.covered = true;
        expect(gate.decide(v) == LagBlock::lag_bound, "no free slot", 0U);
    }
    // Band-edge proof: when the gate admits a lag, the plan from the host upper bound equals the plan of every
    // possible keep (0..window per unread round and lane) across random committed ends near every band edge.
    {
        using strix::attn::DecodeRequestShape;
        const unsigned edges[] = {strix::attn::kDecodeSplitMinKeys, 2049U, strix::attn::kDecodeShortMaxKeys + 1U,
                                  strix::attn::kDecodeMediumMaxKeys + 1U};
        std::uint64_t admitted = 0U, blocked = 0U, compared = 0U;
        for (unsigned seed = 1U; seed <= 4000U; ++seed) {
            const auto r = mix(seed);
            const unsigned window = 2U + static_cast<unsigned>(r % 7U);  // verify rows 2..8
            const unsigned lanes = 1U + static_cast<unsigned>((r >> 8U) % 8U);
            const unsigned edge = edges[(r >> 16U) % 4U];
            LaggedCommitGate gate(true, 64U);
            const unsigned unread = static_cast<unsigned>((r >> 20U) % 2U);
            for (unsigned u = 0U; u < unread; ++u) (void)gate.enqueued();
            std::vector<unsigned> ends(lanes);
            unsigned committed_max = 0U;
            for (unsigned l = 0U; l < lanes; ++l) {
                const auto off = static_cast<unsigned>(mix(r + l) % 48U);
                ends[l] = edge + off > 24U ? edge + off - 24U : 1U;
                committed_max = std::max(committed_max, ends[l]);
            }
            LagRoundView v;
            v.covered = true;
            v.window_rows = window;
            v.plan_by_band = true;
            v.plan_last_key = committed_max;
            const auto block = gate.decide(v);
            if (block != LagBlock::none) {
                expect(block == LagBlock::band_edge, "band-edge block kind", seed);
                ++blocked;
                continue;
            }
            ++admitted;
            DecodeRequestShape host;
            for (unsigned l = 0U; l < lanes; ++l) host.add(window);
            host.last_key = strix::serve::lag_plan_upper_key(committed_max, unread, window);
            const auto host_plan = strix::attn::plan_decode(host, 4U, host.key_bound(1U << 20U, 0U), 8U, 170U, 16U);
            // Random keeps (0..window) of each unread round per lane; trial 0 keeps none, trial 1 keeps all.
            for (unsigned trial = 0U; trial < 64U; ++trial) {
                DecodeRequestShape dev;
                for (unsigned l = 0U; l < lanes; ++l) {
                    unsigned pos = ends[l];
                    for (unsigned u = 0U; u < unread; ++u)
                        pos += trial == 0U ? 0U : trial == 1U ? window :
                               static_cast<unsigned>(mix(seed * 131U + trial * 17U + l * 7U + u) % (window + 1U));
                    dev.add(window, pos);  // this round verifies `window` rows from the device-kept position
                }
                const auto p = strix::attn::plan_decode(dev, 4U, dev.key_bound(1U << 20U, 0U), 8U, 170U, 16U);
                ++compared;
                expect(dev.context_band() == host.context_band(), "band differs under some keep", seed);
                expect(dev.graph_key() == host.graph_key(), "graph key differs under some keep", seed);
                expect(dev.key_bound(1U << 20U, 0U) == host.key_bound(1U << 20U, 0U), "key bound differs", seed);
                expect(p.splits == host_plan.splits && p.matrix_rows == host_plan.matrix_rows &&
                           p.key_block == host_plan.key_block && p.reason == host_plan.reason &&
                           p.tiles == host_plan.tiles,
                       "plan differs under some keep", seed);
            }
        }
        expect(admitted != 0U && blocked != 0U, "band-edge proof covers both outcomes", 0U);
        std::printf("band-edge proof: admitted=%llu blocked=%llu keep_plans_compared=%llu\n",
                    static_cast<unsigned long long>(admitted), static_cast<unsigned long long>(blocked),
                    static_cast<unsigned long long>(compared));
    }
    std::printf("spec-lagged-commit: rounds=%llu aborts=%llu failures=%d\n",
                static_cast<unsigned long long>(total_rounds), static_cast<unsigned long long>(total_aborts), failures);
    return failures == 0 ? 0 : 1;
}

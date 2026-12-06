#pragma once
// Lane overlap of a two-stage layer split serving several independent requests (host only, model- and
// vendor-agnostic).
//
// A layer split decodes one request serially: stage 0, hop, last stage (+ head), id back. With N resident requests
// a cohort step that runs the lanes one after another costs N x (a + hop + b + back) and one device is always idle.
// The lanes are independent, so stage 0 can run lane i+1 while the last stage runs lane i: the step then costs about
// a + N x max(a, b) + hops. Every lane runs the same kernels on the same rows and the same lane state as alone, so the
// ids are the serial loop's (EXACT); only the order of the wire commands changes.
//
// issue(i)   : the lane's stage-0 work and its sends (command + seam).
// finish(i)  : the lane's reply from the last stage (+ its commit).
// overlappable(i): lane i may stay in flight while lane i+1 is issued. A lane is overlappable only when
//   - its finish touches no device state the next lane's forward overwrites, on either rank (e.g. a commit that keeps
//     every staged row is host bookkeeping; a drafter that reads the last forward's hidden rows is not), and
//   - the last stage's reply to it is small enough for the transport to buffer while stage 0 is still sending the
//     next lane's seam (an id: yes; a vocabulary of scores: no).
// At most two lanes are in flight, and finishes keep the issue order, so a last stage that serves commands in arrival
// order needs no change. Deadlock-free under those two conditions: a stage 0 blocked sending lane i+1 waits only for
// the last stage to finish lane i and post its small reply.
// Home: shared (strix/pair); first binder: the ERNIE pair serve lanes (src/ernie/serve/hip_session.hip).
//
// Cross-step cohort rotation keeps one cohort per stage in flight. A cohort may be issued again after
// its previous reply, while the remaining cohorts still occupy later stages.
// With weight work W (shared by the rows of one pass) and per-row state work K (rows x context), grouped costs about
// 2(W + K) and rotated about 2W + K: rotation pays when K is not small next to W (long contexts, several requests),
// and gains nothing when K << W. choose_decode_shape decides from the binder's MEASURED per-stage costs.
// Exactness: every request keeps its rows and state; what changes is the pass a row shares (its other rows AND the
// row count, which may select a different kernel, tiling or split). Any shape other than the binder's current one is
// therefore EXACT only when its batched pass is row-invariant in both senses, which the binder states in
// DecodeShapeInputs::rows_invariant; without it choose_decode_shape keeps grouped.
// With FIFO finishes and blocking sends, each reply path must accommodate up to depth - 1 whole replies while the
// leader sends another seam. A binder whose finish sends a commit must also accommodate that message. After an
// issue/finish failure, the binder tears down the session or accounts for the unfinished rounds.
#include "strix/dist/link_cost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::pair {

// Runs issue(i) then finish(i) for every lane i in [0, lanes), finishes in issue order. When `overlap` is set, a lane
// with overlappable(i) is finished after issue(i + 1); any other lane is finished before the next issue. Returns the
// number of lanes that were finished after their successor's issue (0 when nothing overlapped).
template <class Issue, class Finish, class Overlappable>
std::size_t overlap_two_stage_lanes(std::size_t lanes, Issue&& issue, Finish&& finish, Overlappable&& overlappable,
                                    bool overlap = true) {
    std::optional<std::size_t> pending;
    std::size_t overlapped = 0;
    for (std::size_t i = 0; i < lanes; ++i) {
        issue(i);
        if (pending) {
            finish(*pending);
            pending.reset();
            ++overlapped;
        }
        if (overlap && i + 1U < lanes && overlappable(i)) pending = i;
        else finish(i);
    }
    return overlapped;
}

// One ready row of a decode round. state_cost: the row's per-row state work in the binder's unit (e.g. context rows
// read by attention); only its ratio between rows matters for the split.
struct DecodeRow {
    std::uint32_t lane = 0;
    double state_cost = 0.0;
};

// Each cohort keeps its rows in input (wire) order.
using DecodeCohorts = std::vector<std::vector<std::uint32_t>>;

// Splits the rows into cohorts with balanced state cost, then balanced row count; deterministic (rows are placed
// largest cost first, ties by input position; a row goes to the cohort with the smaller cost sum, then fewer rows,
// then lowest cohort index). Throws on a duplicate lane or a negative / non-finite cost.
inline DecodeCohorts split_decode_cohorts(std::span<const DecodeRow> rows, std::size_t stages = 2U) {
    if (stages == 0U) throw std::invalid_argument("decode cohorts: need at least one stage");
    std::vector<std::size_t> order(rows.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!std::isfinite(rows[i].state_cost) || rows[i].state_cost < 0.0)
            throw std::invalid_argument("decode cohorts: row state cost must be finite and >= 0");
        for (std::size_t j = 0; j < i; ++j)
            if (rows[j].lane == rows[i].lane) throw std::invalid_argument("decode cohorts: duplicate lane");
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t x, std::size_t y) { return rows[x].state_cost > rows[y].state_cost; });
    std::vector<double> cost(stages);
    std::vector<std::vector<std::size_t>> picked(stages);
    for (const auto i : order) {
        std::size_t c = 0;
        for (std::size_t j = 1; j < stages; ++j)
            if (cost[j] < cost[c] || (cost[j] == cost[c] && picked[j].size() < picked[c].size())) c = j;
        cost[c] += rows[i].state_cost;
        picked[c].push_back(i);
    }
    DecodeCohorts out(stages);
    for (std::size_t c = 0; c < stages; ++c) {
        std::sort(picked[c].begin(), picked[c].end());
        for (const auto i : picked[c]) out[c].push_back(rows[i].lane);
    }
    return out;
}

struct RotationStats {
    std::uint64_t issued = 0, finished = 0;
    std::uint64_t overlapped = 0;          // finishes that ran while another cohort was in flight
    std::vector<std::uint64_t> rounds;     // finished rounds per cohort
};

// Rotates stage-count cohorts across steps. issue(c) issues cohort c's next round (its stage-0 work and sends) and returns
// false when the cohort has nothing left to issue, which removes it from the rotation for good. finish(c) takes the
// cohort's reply and commits it. A cohort is never issued while its previous round is unfinished (one step in flight
// per request), at most depth rounds are in flight, and finishes keep the issue order. With one cohort left this is
// the serial loop.
// Membership: the binder may change which rows a cohort carries only inside issue(c) (rows that just finished leave,
// new rows join); a row must never be in both cohorts. A retired cohort does not come back: new rows then join the
// remaining cohorts. To re-split, retire every cohort and call again. The drain is not priced by the steady-state model,
// while grouped_ms / lanes_ms are whole-step makespans (fill and drain included), as their drivers run.
template <class Issue, class Finish>
RotationStats rotate_decode_cohorts(std::size_t stages, Issue&& issue, Finish&& finish,
                                    std::size_t depth = 0U) {
    if (depth == 0U) depth = stages;
    if (stages == 0U || depth > stages) throw std::invalid_argument("decode rotation: invalid stages or depth");
    std::deque<std::size_t> ready(stages), in_flight;
    std::iota(ready.begin(), ready.end(), std::size_t{0});
    RotationStats out;
    out.rounds.resize(stages);
    for (;;) {
        while (!ready.empty() && in_flight.size() < depth) {
            const auto c = ready.front();
            ready.pop_front();
            if (!issue(c)) continue;
            in_flight.push_back(c);
            ++out.issued;
        }
        if (in_flight.empty()) break;
        const auto c = in_flight.front();
        in_flight.pop_front();
        finish(c);
        ready.push_back(c);
        ++out.finished;
        ++out.rounds[c];
        if (!in_flight.empty()) ++out.overlapped;
    }
    return out;
}
template <class Issue, class Finish>
RotationStats rotate_decode_cohorts(Issue&& issue, Finish&& finish) {
    return rotate_decode_cohorts(2U, std::forward<Issue>(issue), std::forward<Finish>(finish));
}

// A caller that receives one HTTP step at a time can fill the two cohorts with distinct one-row
// requests from that step. Keep the existing per-lane drain if a reply or commit needs a barrier.
template <class Issue, class Finish, class Safe>
std::size_t rotate_decode_lane_step(std::size_t lanes, Issue&& issue, Finish&& finish, Safe&& safe, bool overlap) {
    bool rotate = overlap && lanes > 1U;
    for (std::size_t row = 0; rotate && row + 1U < lanes; ++row) rotate = safe(row);
    if (!rotate) return overlap_two_stage_lanes(lanes, issue, finish, safe, overlap);
    std::size_t next = 0;
    std::array<std::size_t, 2> active{};
    const auto stats = rotate_decode_cohorts(active.size(), [&](std::size_t cohort) {
        if (next == lanes) return false;
        active[cohort] = next++;
        issue(active[cohort]);
        return true;
    }, [&](std::size_t cohort) { finish(active[cohort]); });
    return static_cast<std::size_t>(stats.overlapped);
}

// Measured per-stage cost of one batched decode pass: fixed (weights, launches) + per row + per unit of state cost.
struct StageDecodeCost {
    double fixed_ms = 0.0, per_row_ms = 0.0, per_state_ms = 0.0;
    [[nodiscard]] bool valid() const {
        return std::isfinite(fixed_ms) && fixed_ms >= 0.0 && std::isfinite(per_row_ms) && per_row_ms >= 0.0 &&
               std::isfinite(per_state_ms) && per_state_ms >= 0.0 && fixed_ms + per_row_ms > 0.0;  // all-zero = unmeasured
    }
    [[nodiscard]] double ms(std::size_t rows, double state) const {
        return rows == 0U ? 0.0 : fixed_ms + per_row_ms * static_cast<double>(rows) + per_state_ms * state;
    }
};

enum class DecodeShape : std::uint8_t { grouped, rotated, lanes };

struct DecodeShapeInputs {
    StageDecodeCost first, last;     // stage 0 (embedding) and last stage (+ head), measured by the binder
    dist::LinkCost link;             // measured exchange cost (seam down and reply back are one exchange each)
    std::uint64_t seam_row_bytes = 0, reply_row_bytes = 0;
    std::span<const DecodeRow> rows;
    bool rows_invariant = false;     // a row's output depends neither on the other rows nor on the row count (EXACT)
    bool lanes_allowed = true;       // the binder's lanes are overlappable (overlap_two_stage_lanes)
    std::span<const StageDecodeCost> stage_costs{};  // all stages, in order (empty: first and last)
};

struct DecodeShapeChoice {
    DecodeShape shape = DecodeShape::grouped;
    double grouped_ms = 0.0, rotated_ms = 0.0, lanes_ms = 0.0;  // predicted per round; rotated / lanes: +inf if not allowed
    DecodeCohorts cohorts;                                     // the split rotation would use
};

namespace detail {
inline double stage_pass_ms(const DecodeShapeInputs& in, const StageDecodeCost& stage, std::size_t rows,
                            double state, std::size_t index, std::size_t stages) {
    if (rows == 0U) return 0.0;
    const auto n = static_cast<std::uint64_t>(rows);
    double ms = stage.ms(rows, state);
    if (index + 1U < stages) ms += in.link.exchange_us(n * in.seam_row_bytes) / 1000.0;
    if (index > 0U) ms += in.link.exchange_us(n * in.reply_row_bytes) / 1000.0;
    return ms;
}
struct PassTimes {
    double first = 0.0, last = 0.0;  // stage-0 occupancy (work + seam send), last-stage occupancy (work + reply)
};
}  // namespace detail

// Steady-state ms per round of two cohorts rotating on two stages: the slower stage's work on both cohorts, or one
// cohort's own cycle (it cannot be re-issued before its reply), whichever is longer.
inline double rotated_round_ms(const detail::PassTimes& a, const detail::PassTimes& b) {
    return std::max({a.first + b.first, a.last + b.last, a.first + a.last, b.first + b.last});
}

// Makespan of one step of overlap_two_stage_lanes with every lane overlappable (issue i+1 before finish i).
inline double lanes_step_ms(std::span<const detail::PassTimes> lanes) {
    double stage0 = 0.0, done_prev = 0.0, done_prev2 = 0.0;
    for (const auto& lane : lanes) {
        stage0 = std::max(stage0, done_prev2) + lane.first;  // issue(i) runs after finish(i-2)
        const double done = std::max(stage0, done_prev) + lane.last;
        done_prev2 = done_prev;
        done_prev = done;
    }
    return done_prev;
}

// Picks the decode shape for one round from measured costs. A shape replaces grouped (today's default) only when it
// saves more than one measured exchange (latency + tail): the hop model is not finer than that, and when rows cost
// almost nothing rotation and grouped differ by less (rotation adds one hop and hides the reply). Then rotated wins
// ties against lanes.
inline DecodeShapeChoice choose_decode_shape(const DecodeShapeInputs& in) {
    const std::array pair_costs{in.first, in.last};
    const auto stages = in.stage_costs.empty() ? std::span<const StageDecodeCost>(pair_costs) : in.stage_costs;
    if (stages.size() < 2U || !std::ranges::all_of(stages, &StageDecodeCost::valid) || !in.link.valid())
        throw std::invalid_argument("decode shape: stage costs and link cost must be measured");
    for (const auto bytes : {in.seam_row_bytes, in.reply_row_bytes})
        if (bytes != 0U && in.rows.size() > std::numeric_limits<std::uint64_t>::max() / bytes)
            throw std::invalid_argument("decode shape: payload overflows");
    DecodeShapeChoice out;
    out.cohorts = split_decode_cohorts(in.rows, stages.size());
    const auto stage_time = [&](std::size_t i, std::size_t rows, double state) {
        return detail::stage_pass_ms(in, stages[i], rows, state, i, stages.size());
    };
    double total_state = 0.0;
    for (const auto& row : in.rows) total_state += row.state_cost;
    for (std::size_t i = 0; i < stages.size(); ++i)
        out.grouped_ms += stage_time(i, in.rows.size(), total_state);
    constexpr double never = std::numeric_limits<double>::infinity();
    out.rotated_ms = never;
    out.lanes_ms = never;
    if (in.rows_invariant && in.rows.size() >= 2U) {
        out.rotated_ms = 0.0;
        std::vector<double> work(stages.size());
        for (const auto& cohort : out.cohorts) {
            double state = 0.0, cycle = 0.0;
            for (const auto lane : cohort)
                for (const auto& row : in.rows)
                    if (row.lane == lane) state += row.state_cost;
            for (std::size_t i = 0; i < stages.size(); ++i) {
                const double ms = stage_time(i, cohort.size(), state);
                work[i] += ms;
                cycle += ms;
            }
            out.rotated_ms = std::max(out.rotated_ms, cycle);
        }
        out.rotated_ms = std::max(out.rotated_ms, *std::ranges::max_element(work));
    }
    if (in.rows_invariant && in.lanes_allowed && in.rows.size() > 1U) {
        std::vector<double> stage_free(stages.size()), replies(stages.size());
        for (std::size_t r = 0; r < in.rows.size(); ++r) {
            const auto slot = r % stages.size();
            double done = replies[slot];
            for (std::size_t i = 0; i < stages.size(); ++i) {
                done = std::max(done, stage_free[i]) + stage_time(i, 1U, in.rows[r].state_cost);
                stage_free[i] = done;
            }
            replies[slot] = done;
        }
        out.lanes_ms = stage_free.back();
    }
    const double beat = out.grouped_ms - (in.link.latency_us + in.link.tail_us) / 1000.0;
    if (out.rotated_ms < beat && out.rotated_ms <= out.lanes_ms) out.shape = DecodeShape::rotated;
    else if (out.lanes_ms < beat && out.lanes_ms < out.rotated_ms) out.shape = DecodeShape::lanes;
    return out;
}

}  // namespace strix::pair

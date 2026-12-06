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
// Cross-step cohort rotation (below overlap_two_stage_lanes). The lane overlap above drains at the end of every
// step and runs one row per lane, so it reads every stage's weights once per row. A grouped pass reads them once per
// round but leaves one device idle. Rotation keeps two cohorts of rows (each one batched pass) in flight ACROSS steps:
// cohort c is issued for its next round as soon as its own previous reply is in, while the other cohort is still on
// the last stage. Per round, stage s then works on both cohorts back to back:
//   grouped : a(N) + hop(N) + b(N) + back(N)
//   rotated : max(a(A)+hop(A) + a(B)+hop(B), b(A)+back(A) + b(B)+back(B), cycle(A), cycle(B))
// With weight work W (shared by the rows of one pass) and per-row state work K (rows x context), grouped costs about
// 2(W + K) and rotated about 2W + K: rotation pays when K is not small next to W (long contexts, several requests),
// and gains nothing when K << W. choose_decode_shape decides from the binder's MEASURED per-stage costs.
// Exactness: every request keeps its rows and state; what changes is the pass a row shares (its other rows AND the
// row count, which may select a different kernel, tiling or split). Any shape other than the binder's current one is
// therefore EXACT only when its batched pass is row-invariant in both senses, which the binder states in
// DecodeShapeInputs::rows_invariant; without it choose_decode_shape keeps grouped.
// Deadlock rule (blocking, one-directional sends; not a symmetric exchange): with FIFO finishes at most one reply is
// unread, so the transport must buffer one whole cohort reply (reply_row_bytes x rows) plus any commit message the
// binder's finish sends, while stage 0 is still sending the other cohort's seam.
// Failure: if issue or finish throws, up to two rounds may be on the wire with replies unread; the binder must tear
// down the pair session (as every pair wire error does) or track its in-flight rounds itself.
#include "strix/dist/link_cost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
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

// Two cohorts, each in the input (wire) order.
using DecodeCohorts = std::array<std::vector<std::uint32_t>, 2>;

// Splits the rows into two cohorts with balanced state cost, then balanced row count; deterministic (rows are placed
// largest cost first, ties by input position; a row goes to the cohort with the smaller cost sum, then fewer rows,
// then cohort 0). Throws on a duplicate lane or a negative / non-finite cost.
inline DecodeCohorts split_decode_cohorts(std::span<const DecodeRow> rows) {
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
    std::array<double, 2> cost{0.0, 0.0};
    std::array<std::vector<std::size_t>, 2> picked;
    for (const auto i : order) {
        std::size_t c = 0;
        if (cost[1] < cost[0] || (cost[1] == cost[0] && picked[1].size() < picked[0].size())) c = 1;
        cost[c] += rows[i].state_cost;
        picked[c].push_back(i);
    }
    DecodeCohorts out;
    for (std::size_t c = 0; c < 2; ++c) {
        std::sort(picked[c].begin(), picked[c].end());
        for (const auto i : picked[c]) out[c].push_back(rows[i].lane);
    }
    return out;
}

struct RotationStats {
    std::uint64_t issued = 0, finished = 0;
    std::uint64_t overlapped = 0;          // finishes that ran while the other cohort was in flight
    std::array<std::uint64_t, 2> rounds{};  // finished rounds per cohort
};

// Rotates two cohorts across steps. issue(c) issues cohort c's next round (its stage-0 work and sends) and returns
// false when the cohort has nothing left to issue, which removes it from the rotation for good. finish(c) takes the
// cohort's reply and commits it. A cohort is never issued while its previous round is unfinished (one step in flight
// per request), at most two rounds are in flight, and finishes keep the issue order. With one cohort left this is
// the serial loop.
// Membership: the binder may change which rows a cohort carries only inside issue(c) (rows that just finished leave,
// new rows join); a row must never be in both cohorts. A retired cohort does not come back: new rows then join the
// remaining one and the run is the serial grouped loop until both drain. To re-split, return false from both issues
// and call again; that drain (one round without overlap) is not priced by rotated_round_ms, a steady-state period,
// while grouped_ms / lanes_ms are whole-step makespans (fill and drain included), as their drivers run.
template <class Issue, class Finish>
RotationStats rotate_decode_cohorts(Issue&& issue, Finish&& finish) {
    std::array<bool, 2> alive{true, true}, in_flight{false, false};
    std::array<std::size_t, 2> fifo{};
    std::size_t queued = 0;
    RotationStats out;
    for (;;) {
        for (std::size_t c = 0; c < 2; ++c) {
            if (!alive[c] || in_flight[c]) continue;
            if (!issue(c)) {
                alive[c] = false;
                continue;
            }
            in_flight[c] = true;
            fifo[queued++] = c;
            ++out.issued;
        }
        if (queued == 0U) break;
        const auto c = fifo[0];
        fifo[0] = fifo[1];
        --queued;
        finish(c);
        in_flight[c] = false;
        ++out.finished;
        ++out.rounds[c];
        if (queued != 0U) ++out.overlapped;
    }
    return out;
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
};

struct DecodeShapeChoice {
    DecodeShape shape = DecodeShape::grouped;
    double grouped_ms = 0.0, rotated_ms = 0.0, lanes_ms = 0.0;  // predicted per round; rotated / lanes: +inf if not allowed
    DecodeCohorts cohorts;                                     // the split rotation would use
};

namespace detail {
struct PassTimes {
    double first = 0.0, last = 0.0;  // stage-0 occupancy (work + seam send), last-stage occupancy (work + reply)
};
inline PassTimes pass_times(const DecodeShapeInputs& in, std::size_t rows, double state) {
    if (rows == 0U) return {};
    const auto n = static_cast<std::uint64_t>(rows);
    return {in.first.ms(rows, state) + in.link.exchange_us(n * in.seam_row_bytes) / 1000.0,
            in.last.ms(rows, state) + in.link.exchange_us(n * in.reply_row_bytes) / 1000.0};
}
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
    if (!in.first.valid() || !in.last.valid() || !in.link.valid())
        throw std::invalid_argument("decode shape: stage costs and link cost must be measured");
    DecodeShapeChoice out;
    out.cohorts = split_decode_cohorts(in.rows);
    double total_state = 0.0;
    for (const auto& row : in.rows) total_state += row.state_cost;
    const auto all = detail::pass_times(in, in.rows.size(), total_state);
    out.grouped_ms = all.first + all.last;
    constexpr double never = std::numeric_limits<double>::infinity();
    out.rotated_ms = never;
    out.lanes_ms = never;
    if (in.rows_invariant && !out.cohorts[0].empty() && !out.cohorts[1].empty()) {
        std::array<double, 2> state{};
        for (std::size_t c = 0; c < 2; ++c)
            for (const auto lane : out.cohorts[c])
                for (const auto& row : in.rows)
                    if (row.lane == lane) state[c] += row.state_cost;
        out.rotated_ms = rotated_round_ms(detail::pass_times(in, out.cohorts[0].size(), state[0]),
                                          detail::pass_times(in, out.cohorts[1].size(), state[1]));
    }
    if (in.rows_invariant && in.lanes_allowed && in.rows.size() > 1U) {
        std::vector<detail::PassTimes> lanes;
        lanes.reserve(in.rows.size());
        for (const auto& row : in.rows) lanes.push_back(detail::pass_times(in, 1U, row.state_cost));
        out.lanes_ms = lanes_step_ms(lanes);
    }
    const double beat = out.grouped_ms - (in.link.latency_us + in.link.tail_us) / 1000.0;
    if (out.rotated_ms < beat && out.rotated_ms <= out.lanes_ms) out.shape = DecodeShape::rotated;
    else if (out.lanes_ms < beat && out.lanes_ms < out.rotated_ms) out.shape = DecodeShape::lanes;
    return out;
}

}  // namespace strix::pair

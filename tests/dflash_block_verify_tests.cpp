// The block drafter as the proposal source of a greedy verify window, host only:
//   - spec::dflash::PostMixTapLedger (strix/spec/dflash/post_mix_ledger.hpp): rows ahead of the frontier, prefix
//     commits, layer-major blocks, rewinds, restarts and the closing rules;
//   - spec::dflash::BlockProposalController (strix/spec/dflash/block_proposal.hpp): synchronisation, declines,
//     restarts, the learned row acceptance;
//   - greedy token identity: a host target with a recurrent state and a per-row KV history, verified by a window that
//     evaluates [pending, proposal...], commits the accepted prefix plus the target's next id and rolls the rest back
//     (the HipMtpWindowVerifier contract), against target-only greedy decoding. Rejections at row 0, row 1, row k and
//     full-block acceptance, EOS inside a window, the token budget, cycles the proposer declines and a plane that
//     closes. Every commit also checks that the plane holds exactly the serial taps of the committed rows.
#include "strix/spec/dflash/block_proposal.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/verify/block_proposer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strix::spec::BlockCycle;
using strix::spec::BlockProposal;
using strix::spec::dflash::BlockProposalController;
using strix::spec::dflash::PostMixTapLedger;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Ledger
void ledger_rules() {
    using Capture = PostMixTapLedger::Capture;
    {
        PostMixTapLedger l(3U, 64U);
        for (unsigned t = 0U; t < 3U; ++t) check(l.capture(t, 0U) == Capture::store, "ledger: first position stores");
        check(l.commit(0U) && l.committed() == 1U, "ledger: one serial row commits");
        check(l.capture(0U, 1U) == Capture::store && l.capture(1U, 1U) == Capture::store, "ledger: partial row");
        check(!l.commit(1U) && l.closed() == "a committed position misses a tapped layer", "ledger: a missing tap closes");
        check(l.capture(0U, 1U) == Capture::ignore, "ledger: a closed ledger stores nothing");
        check(l.capture(0U, 0U) == Capture::restart && l.closed().empty() && l.committed() == 0U,
              "ledger: position 0 after a commit starts a new sequence and reopens");
    }
    {
        // A verify window: rows 4 .. 11 tapped layer-major, three committed, the rest dropped.
        PostMixTapLedger l(2U, 64U);
        for (std::uint64_t p = 0U; p < 4U; ++p)
            for (unsigned t = 0U; t < 2U; ++t) (void)l.capture(t, p);
        check(l.commit_through(4U), "ledger: prompt rows commit");
        for (unsigned t = 0U; t < 2U; ++t)
            for (std::uint64_t p = 4U; p < 12U; ++p) check(l.capture(t, p) == Capture::store, "ledger: window rows store");
        check(l.pending_rows() == 8U && l.complete(11U), "ledger: window rows wait for their commit");
        check(l.commit_through(7U) && l.committed() == 7U && l.pending_rows() == 0U,
              "ledger: an accepted prefix commits and the rejected rows drop");
        check(!l.complete(7U), "ledger: a dropped row holds no tap");
        // The next window recomputes position 7: it must store all its taps again before it commits.
        (void)l.capture(0U, 7U);
        check(!l.commit_through(8U), "ledger: a dropped row is not committed by a partial recompute");
    }
    {
        // A tiled prompt block: every tapped layer of 16 rows, then the next layer; then a rewind.
        PostMixTapLedger l(3U, 64U);
        for (unsigned t = 0U; t < 3U; ++t)
            for (std::uint64_t p = 0U; p < 16U; ++p)
                check(l.capture(t, p) == Capture::store, "ledger: layer-major block rows store (no restart)");
        check(l.commit_through(16U), "ledger: a layer-major block commits");
        for (unsigned t = 0U; t < 3U; ++t) (void)l.capture(t, 10U);
        check(l.committed() == 10U && l.commit_through(11U), "ledger: a tap below the frontier rewinds to it");
        check(!l.commit_through(5U) && !l.closed().empty(), "ledger: a commit behind the frontier closes");
    }
    {
        // A recomputed position 0 that was never committed (a calibration replay before the prompt).
        PostMixTapLedger l(1U, 8U);
        (void)l.capture(0U, 0U);
        (void)l.capture(0U, 1U);
        check(l.capture(0U, 0U) == Capture::restart && l.pending_rows() == 1U, "ledger: a held position 0 restarts");
        check(l.capture(0U, 8U) == Capture::ignore && l.closed() == "the tap plane capacity is exhausted",
              "ledger: the capacity closes");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host target: a recurrent state carried row to row plus a KV history; the selection of a row and its taps are pure
// functions of the committed prefix and the row's input, so a rolled-back window leaves no trace.
constexpr std::uint32_t kVocab = 61U;
constexpr unsigned kTaps = 3U;
constexpr std::uint32_t kEos = 60U;

std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    h *= 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 31U);
}

struct Target {
    struct Row {
        std::uint64_t state = 0U;       // recurrent state after the row
        std::uint32_t selection = 0U;   // the target's greedy id after the row
        std::array<std::uint64_t, kTaps> taps{};
    };
    std::uint64_t state = 0x5eedU;      // committed recurrent state
    std::vector<std::uint32_t> kv;      // committed inputs (one KV row per position)
    std::uint64_t rows_computed = 0U, forwards = 0U;
    bool allow_eos = true;

    [[nodiscard]] Row row(std::uint64_t before, std::uint32_t input, std::uint64_t position,
                          std::span<const std::uint32_t> history) const {
        Row r;
        // Attention over the visible history (committed KV plus the window's earlier rows).
        std::uint64_t attention = 0U;
        for (std::size_t i = history.size() > 6U ? history.size() - 6U : 0U; i < history.size(); ++i)
            attention = mix(attention, history[i]);
        r.state = mix(mix(before, input), position);
        const auto h = mix(r.state, attention);
        for (unsigned t = 0U; t < kTaps; ++t) r.taps[t] = mix(h, t + 1U);
        // A mostly predictable stream: a drafter that follows it gets long blocks.
        auto pick = static_cast<std::uint32_t>((input * 7U + 3U + (h % 5U == 0U ? h % 11U : 0U)) % (kVocab - 1U));
        if (allow_eos && position > 150U && h % 37U == 0U) pick = kEos;
        r.selection = pick;
        return r;
    }
    // Serial reference row at the frontier (commits it).
    Row step(std::uint32_t input) {
        auto r = row(state, input, kv.size(), kv);
        state = r.state;
        kv.push_back(input);
        ++rows_computed;
        ++forwards;
        return r;
    }
};

// Target-only greedy decoding: the reference stream.
std::vector<std::uint32_t> greedy_reference(std::span<const std::uint32_t> prompt, std::size_t generate, bool eos) {
    Target t;
    t.allow_eos = eos;
    std::uint32_t next = 0U;
    for (const auto id : prompt) next = t.step(id).selection;
    std::vector<std::uint32_t> out{next};
    while (out.size() < generate && out.back() != kEos) out.push_back(t.step(out.back()).selection);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Drafter operations over a host plane: the controller's Ops concept.
struct Plane {
    PostMixTapLedger ledger{kTaps, 4096U};
    std::vector<std::array<std::uint64_t, kTaps>> rows = std::vector<std::array<std::uint64_t, kTaps>>(4096U);
    std::vector<std::array<std::uint64_t, kTaps>> serial;  // [position] taps of the committed serial rows
    std::uint64_t mismatches = 0U;
    bool drop_next = false;  // drop one tap (a row computed without the tap observer)

    void capture(unsigned tap, std::uint64_t position, std::uint64_t value) {
        if (drop_next && tap == 1U) {
            drop_next = false;
            return;
        }
        const auto verdict = ledger.capture(tap, position);
        if (verdict != PostMixTapLedger::Capture::ignore) rows[position][tap] = value;
    }
    bool commit_through(std::uint64_t end) {
        const auto from = ledger.committed();
        if (!ledger.commit_through(end)) return false;
        for (auto p = from; p < end; ++p)
            if (p >= serial.size() || rows[p] != serial[p]) ++mismatches;
        return true;
    }
};

struct Script {
    // Per proposal (in order): the row of the first wrong id (std::nullopt: every id right).
    std::vector<std::optional<std::uint32_t>> wrong_at;
    std::size_t next = 0U;
};

struct Ops {
    Plane* plane = nullptr;
    Target* target = nullptr;  // the drafter's oracle: continues the committed target stream
    Script* script = nullptr;
    std::uint32_t depth = 7U;
    std::uint32_t anchor = 0U;
    std::uint64_t position = 0U;
    std::uint64_t restarts = 0U, accepts = 0U;

    bool commit_through(std::uint64_t end) { return plane->commit_through(end); }
    std::string closed() const { return plane->ledger.closed(); }
    void restart(std::uint32_t a, std::uint64_t p) {
        if (plane->ledger.committed() != p) throw std::logic_error("restart off the committed taps");
        anchor = a;
        position = p;
        ++restarts;
    }
    void draft(std::uint32_t k, std::vector<std::uint32_t>& out) {
        if (plane->ledger.committed() != position) throw std::logic_error("draft off the committed taps");
        // The true continuation from the anchor (a perfect drafter), then the script's error.
        auto copy = *target;
        std::uint32_t input = anchor;
        std::uint32_t wrong = UINT32_MAX;  // no wrong row
        if (script->next < script->wrong_at.size() && script->wrong_at[script->next].has_value())
            wrong = script->wrong_at[script->next].value();
        ++script->next;
        for (std::uint32_t j = 0U; j < k; ++j) {
            const auto r = copy.row(copy.state, input, copy.kv.size(), copy.kv);
            copy.state = r.state;
            copy.kv.push_back(input);
            auto id = r.selection;
            if (wrong == j) id = (id + 1U) % (kVocab - 1U);
            out.push_back(id);
            input = r.selection;
        }
    }
    void accept(std::span<const std::uint32_t> emitted) {
        anchor = emitted.back();
        position += emitted.size();
        ++accepts;
    }
    std::uint32_t max_depth() const { return depth; }
};

// The verify-window owner (the HipMtpGreedyRuntime + HipMtpWindowVerifier contract on the host).
struct Owner {
    Target target;
    Plane* plane = nullptr;
    std::uint32_t window_rows = 8U;   // largest window: 1 + candidates
    bool replay_serial = false;       // a rejected window restores and replays the kept rows serially
    std::uint64_t cycles = 0U;

    // One window over [pending, candidates...]; returns the published ids (the last one stays pending).
    std::vector<std::uint32_t> verify(std::uint32_t pending, std::span<const std::uint32_t> candidates,
                                      std::uint32_t budget, std::uint32_t& accepted) {
        const auto base = target.kv.size();
        std::vector<std::uint32_t> inputs{pending};
        inputs.insert(inputs.end(), candidates.begin(), candidates.end());
        // Every row of the window, computed from the committed state (the window's own rows are visible to later ones).
        std::vector<Target::Row> rows;
        auto state = target.state;
        auto history = target.kv;
        for (std::size_t r = 0U; r < inputs.size(); ++r) {
            rows.push_back(target.row(state, inputs[r], base + r, history));
            state = rows.back().state;
            history.push_back(inputs[r]);
        }
        ++target.forwards;
        target.rows_computed += rows.size();
        // Taps arrive layer-major over the window's rows (one observer call per step).
        for (unsigned t = 0U; t < kTaps; ++t)
            for (std::size_t r = 0U; r < rows.size(); ++r) plane->capture(t, base + r, rows[r].taps[t]);
        std::vector<std::uint32_t> selections;
        for (const auto& r : rows) selections.push_back(r.selection);
        accepted = strix::spec::greedy_accepted_prefix(candidates, selections);
        // Kept rows: the accepted prefix, cut at EOS and at the budget.
        std::uint32_t keep = 0U;
        std::vector<std::uint32_t> emitted;
        while (keep <= accepted && emitted.size() < budget) {
            emitted.push_back(selections[keep]);
            ++keep;
            if (emitted.back() == kEos) break;
        }
        accepted = std::min(accepted, keep - 1U);
        if (replay_serial && keep < rows.size()) {
            // Restore the checkpoint and recompute the kept rows serially (their taps arrive again).
            for (std::uint32_t r = 0U; r < keep; ++r) {
                const auto row = target.step(inputs[r]);
                for (unsigned t = 0U; t < kTaps; ++t) plane->capture(t, base + r, row.taps[t]);
                if (row.selection != selections[r]) throw std::logic_error("a replayed row differs from its window row");
            }
        } else {
            for (std::uint32_t r = 0U; r < keep; ++r) {
                target.state = rows[r].state;
                target.kv.push_back(inputs[r]);
            }
        }
        for (std::uint32_t r = 0U; r < keep; ++r) plane->serial.push_back(rows[r].taps);
        return emitted;
    }
};

struct RunResult {
    std::vector<std::uint32_t> stream;
    std::uint64_t forwards = 0U;
    strix::spec::dflash::BlockProposalStats stats;
    std::uint64_t mismatches = 0U;
    std::uint64_t restarts = 0U;
};

// The greedy cycle loop: the proposer first, the owner's own (empty) drafts when it declines.
RunResult run_speculative(std::span<const std::uint32_t> prompt, std::size_t generate, Script script, bool eos,
                          bool replay_serial, std::optional<std::uint64_t> drop_tap_at = std::nullopt,
                          std::uint32_t window_rows = 8U) {
    Plane plane;
    Owner owner;
    owner.plane = &plane;
    owner.target.allow_eos = eos;
    owner.replay_serial = replay_serial;
    owner.window_rows = window_rows;
    // Prompt rows (a tiled block: layer-major taps), then the first selection is pending.
    std::vector<Target::Row> prompt_rows;
    for (const auto id : prompt) prompt_rows.push_back(owner.target.step(id));
    for (unsigned t = 0U; t < kTaps; ++t)
        for (std::size_t p = 0U; p < prompt_rows.size(); ++p) plane.capture(t, p, prompt_rows[p].taps[t]);
    for (const auto& r : prompt_rows) plane.serial.push_back(r.taps);
    Ops ops;
    ops.plane = &plane;
    ops.target = &owner.target;
    ops.script = &script;
    BlockProposalController<Ops> proposer(ops);
    std::vector<std::uint32_t> stream{prompt_rows.back().selection};
    BlockProposal proposal;
    while (stream.size() < generate && stream.back() != kEos) {
        const auto pending = stream.back();
        const auto position = owner.target.kv.size();
        const auto budget = static_cast<std::uint32_t>(generate - stream.size());
        const auto depth = std::min<std::uint32_t>(owner.window_rows - 1U, budget - 1U);
        if (drop_tap_at && position >= *drop_tap_at) {
            plane.drop_next = true;
            drop_tap_at.reset();
        }
        proposer.propose(pending, position, depth, proposal);
        if (proposal.tokens.size() > depth || proposal.acceptance.size() != proposal.tokens.size())
            check(false, "loop: a proposal exceeds its depth or misses its acceptance");
        const bool proposed = !proposal.tokens.empty();
        std::uint32_t accepted = 0U;
        auto emitted = owner.verify(pending, proposal.tokens, budget, accepted);
        proposer.committed(BlockCycle{pending, position, emitted,
                                      static_cast<std::uint32_t>(proposal.tokens.size()), accepted, proposed});
        stream.insert(stream.end(), emitted.begin(), emitted.end());
        ++owner.cycles;
    }
    // The pending id is never computed: the reference stream ends at the same id.
    return {stream, owner.target.forwards, proposer.stats(), plane.mismatches, proposer.ops().restarts};
}

std::vector<std::uint32_t> prompt_ids() {
    std::vector<std::uint32_t> p;
    for (std::uint32_t i = 0U; i < 24U; ++i) p.push_back((i * 13U + 5U) % (kVocab - 1U));
    return p;
}

void identity_rejection_positions() {
    const auto prompt = prompt_ids();
    constexpr std::size_t generate = 120U;
    const auto reference = greedy_reference(prompt, generate, false);
    // Per round: rejected at row 0, row 1, row k = 4, full-block acceptance, repeated.
    Script script;
    for (int i = 0; i < 40; ++i) {
        script.wrong_at.push_back(0U);
        script.wrong_at.push_back(1U);
        script.wrong_at.push_back(4U);
        script.wrong_at.push_back(std::nullopt);
    }
    for (const bool replay : {false, true}) {
        const auto run = run_speculative(prompt, generate, script, false, replay);
        check(run.stream == reference, replay ? "identity: replayed windows equal target-only greedy"
                                              : "identity: prefix windows equal target-only greedy");
        check(run.mismatches == 0U, "identity: the plane holds the serial taps of every committed row");
        const auto& h = run.stats.accepted_histogram;
        check(h.size() == 8U && h[0] > 0U && h[1] > 0U && h[4] > 0U && h[7] > 0U,
              "identity: rounds rejected at rows 0, 1 and 4 and fully accepted");
        check(run.stats.foreign == 0U && run.restarts == 1U && run.stats.closed.empty(),
              "identity: the drafter stays in step (one start, no foreign cycle)");
        check(run.stats.emitted == run.stats.accepted + run.stats.rounds, "identity: each round emits accepted + 1");
        if (!replay) check(run.forwards < reference.size(), "identity: fewer target passes than emitted ids");
    }
}

void identity_full_blocks() {
    const auto prompt = prompt_ids();
    constexpr std::size_t generate = 97U;
    const auto reference = greedy_reference(prompt, generate, false);
    const auto run = run_speculative(prompt, generate, Script{}, false, false);
    check(run.stream == reference, "full blocks: equal to target-only greedy");
    check(run.stats.tokens_per_round() > 7.0, "full blocks: 1 + 7 ids per window while the budget allows");
    check(run.stream.size() == generate, "full blocks: the budget cuts the last window");
}

void identity_eos_and_narrow_windows() {
    const auto prompt = prompt_ids();
    constexpr std::size_t generate = 400U;
    const auto reference = greedy_reference(prompt, generate, true);
    check(!reference.empty() && reference.back() == kEos, "eos: the reference stream stops at its EOS");
    for (const std::uint32_t rows : {2U, 4U, 8U}) {
        Script script;
        for (int i = 0; i < 200; ++i) script.wrong_at.push_back(i % 3 == 0 ? std::optional<std::uint32_t>(2U) : std::nullopt);
        const auto run = run_speculative(prompt, generate, script, true, rows == 4U, std::nullopt, rows);
        check(run.stream == reference, "eos: windows of 2, 4 and 8 rows equal target-only greedy through the EOS");
        check(run.mismatches == 0U, "eos: committed taps are the serial taps");
    }
}

void identity_closed_plane() {
    const auto prompt = prompt_ids();
    constexpr std::size_t generate = 110U;
    const auto reference = greedy_reference(prompt, generate, false);
    Script script;
    for (int i = 0; i < 60; ++i) script.wrong_at.push_back(3U);
    const auto run = run_speculative(prompt, generate, script, false, false, 60U);
    check(run.stream == reference, "closed plane: the owner's cycles keep target-only greedy");
    check(run.stats.closed == "a committed position misses a tapped layer" && run.stats.declined > 0U &&
              run.stats.foreign > 0U,
          "closed plane: a missing tap closes the plane and the owner drafts by itself");
    check(run.mismatches == 0U, "closed plane: nothing uncommitted was published");
}

// ---------------------------------------------------------------------------------------------------------------
// Controller details.
void controller_rules() {
    Plane plane;
    Target target;
    Script script;
    Ops ops{&plane, &target, &script, 7U};
    BlockProposalController<Ops> c(ops);
    BlockProposal out;
    c.propose(1U, 0U, 0U, out);
    check(out.tokens.empty() && c.stats().declined == 1U && c.stats().closed.empty(), "controller: depth 0 declines");
    c.propose(1U, 3U, 5U, out);
    check(out.tokens.empty() && !c.stats().closed.empty(), "controller: a plane short of the anchor declines");
    // A foreign cycle leaves the drafter out of step: the next proposal restarts it.
    Plane plane2;
    Target target2;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        const auto r = target2.step(i);
        for (unsigned t = 0U; t < kTaps; ++t) plane2.capture(t, i, r.taps[t]);
        plane2.serial.push_back(r.taps);
    }
    Script none;
    Ops ops2{&plane2, &target2, &none, 7U};
    BlockProposalController<Ops> d(ops2);
    d.propose(9U, 4U, 3U, out);
    check(out.tokens.size() == 3U && out.acceptance.size() == 3U && out.acceptance[0] > 0.0 && out.acceptance[0] < 1.0,
          "controller: a proposal of the requested depth with prior acceptance");
    std::vector<std::uint32_t> emitted{7U};
    d.committed(BlockCycle{9U, 4U, emitted, 3U, 0U, false});
    check(d.stats().foreign == 1U && d.stats().rounds == 0U, "controller: a cycle it did not draft is foreign");
    const auto restarts = d.ops().restarts;
    // Make the plane reach position 5 and propose again: a restart at the new anchor.
    const auto r = target2.step(9U);
    for (unsigned t = 0U; t < kTaps; ++t) plane2.capture(t, 4U, r.taps[t]);
    plane2.serial.push_back(r.taps);
    d.propose(7U, 5U, 2U, out);
    check(out.tokens.size() == 2U && d.ops().restarts == restarts + 1U, "controller: out of step restarts");
    // Learned acceptance: rows that keep failing at row 0 lower the first row's estimate.
    strix::spec::dflash::RowAcceptance rows(4U);
    const auto before = rows.at(0U);
    for (int i = 0; i < 20; ++i) rows.observe(4U, 0U);
    check(rows.at(0U) < before && rows.at(1U) == before, "controller: row 0 learns, unreached rows keep the prior");
    for (int i = 0; i < 40; ++i) rows.observe(4U, 4U);
    check(rows.at(3U) > 0.9, "controller: accepted rows raise their estimate");
}

}  // namespace

int main() {
    ledger_rules();
    controller_rules();
    identity_rejection_positions();
    identity_full_blocks();
    identity_eos_and_narrow_windows();
    identity_closed_plane();
    if (failures != 0) {
        std::fprintf(stderr, "dflash block verify tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS dflash block verify tests\n");
    return 0;
}

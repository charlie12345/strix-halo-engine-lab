// Host unit and oracle tests of the paged-history trigram lookup (strix/spec/lookup/device_paged_lookup.hpp): the
// query against an exhaustive scan (longest suffix >= 6, newest source on a tie) whenever no index set has evicted,
// against an independent model of the 4-way sets always, soundness of every proposal, the copy bounds by cohort width,
// lane retirement, the multi-slot token arena, and histories of 1 Mi tokens (a source ~1 Mi tokens back, and measured
// retention by distance on a high-entropy history). Prints one PASS line; exit 0 only on PASS.
#include "strix/spec/lookup/device_paged_lookup.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace strix::lookup;
using paged::Proposal;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

struct Best {
    std::uint32_t length = 0, end = 0;
};

// q[i] of the oracle: plain vector + pending.
std::uint32_t query_token(const std::vector<std::uint32_t>& h, std::uint32_t pending, std::size_t i) {
    return i == h.size() ? pending : h[i];
}
std::uint32_t oracle_length(const std::vector<std::uint32_t>& h, std::uint32_t pending, std::size_t end) {
    std::uint32_t length = 0;
    while (length < 64U && length <= end && h[end - length] == query_token(h, pending, h.size() - length)) ++length;
    return length;
}
// Exhaustive scan of every source end: longest suffix (>= 6, counted to 64), newest on a tie.
Best exhaustive(const std::vector<std::uint32_t>& h, std::uint32_t pending) {
    Best best;
    for (std::size_t end = 0; end + 2U <= h.size(); ++end) {
        const auto length = oracle_length(h, pending, end);
        if (length >= 6U && length >= best.length) best = {length, static_cast<std::uint32_t>(end)};
    }
    return best;
}

// Independent model of the index: per set, the positions of its 4 newest insertions (newest first) with their hash.
struct SetModel {
    struct Entry {
        std::uint32_t hash, position;
    };
    std::unordered_map<std::uint32_t, std::deque<Entry>> sets;
    bool evicted = false;

    void append(const std::vector<std::uint32_t>& h) {  // h.back() was just committed
        const auto p = h.size() - 1U;
        if (p % 4U != 3U) return;
        const auto hash = paged::trigram_hash(h[p - 2U], h[p - 1U], h[p]);
        auto& set = sets[hash & 0x3fffU];
        set.push_front({hash, static_cast<std::uint32_t>(p)});
        if (set.size() > 4U) {
            set.pop_back();
            evicted = true;
        }
    }
    Best query(const std::vector<std::uint32_t>& h, std::uint32_t pending) const {
        Best best;
        for (std::size_t j = 0; j < 4U && h.size() >= j + 2U; ++j) {
            const auto last = h.size() - j;
            const auto hash = paged::trigram_hash(query_token(h, pending, last - 2U), query_token(h, pending, last - 1U),
                query_token(h, pending, last));
            const auto found = sets.find(hash & 0x3fffU);
            if (found == sets.end()) continue;
            for (const auto& entry : found->second) {
                if ((entry.hash >> 21U) != (hash >> 21U)) continue;
                const std::size_t end = entry.position + j;
                if (end + 2U > h.size()) continue;
                const auto length = oracle_length(h, pending, end);
                if (length < 6U) continue;
                if (length > best.length || (length == best.length && end > best.end))
                    best = {length, static_cast<std::uint32_t>(end)};
            }
        }
        return best;
    }
};

// The proposal is a real match of the reported length and copies the committed continuation.
void check_sound(const std::vector<std::uint32_t>& h, std::uint32_t pending, std::uint32_t room, const Proposal& p) {
    if (p.match_length == 0U) {
        require(p.count == 0U, "no match proposes nothing");
        return;
    }
    require(p.match_length >= 6U && p.source_end + 2U <= h.size(), "match bounds");
    require(oracle_length(h, pending, p.source_end) == p.match_length, "reported length is the real suffix length");
    const auto rows = std::min<std::size_t>({room, 15U, h.size() - 1U - p.source_end});
    require(p.count == rows, "copy length is min(room, 15, committed continuation)");
    for (std::uint32_t k = 0; k < p.count; ++k)
        require(p.tokens[k] == h[p.source_end + 1U + k], "copied tokens are the source continuation");
}
void check_equals(const Proposal& p, const Best& expected, const char* what) {
    require(p.match_length == expected.length && (expected.length == 0U || p.source_end == expected.end), what);
}

struct Stream {
    paged::TokenArena arena;
    paged::Slot slot;
    std::vector<std::uint32_t> h;
    SetModel model;

    explicit Stream(std::uint32_t pages = 8U) : arena(pages), slot(arena) {}
    void append(std::uint32_t token) {
        require(slot.append(token), "stream append");
        h.push_back(token);
        model.append(h);
    }
    void append(const std::vector<std::uint32_t>& tokens) {
        for (const auto t : tokens) append(t);
    }
};

void check_constants() {
    require(paged::kIndexBytes == 256U * 1024U && paged::kWays == 4U && paged::kSets == 16384U, "256 KiB, 4 ways");
    require(paged::kMaxHistory == 1048576U && paged::kHistoryMaxPages == 1024U, "1 Mi tokens in 1,024 pages");
    require(paged::kMinSuffix == 6U && paged::kMaxCopy == 15U, "suffix and copy bounds");
    require(paged::copy_cap(1U) == 15U && paged::copy_cap(4U) == 15U && paged::copy_cap(5U) == 7U &&
            paged::copy_cap(8U) == 7U, "copy cap by cohort width");
    require(parse_paged_lookup_mode("") == PagedLookupMode::off && parse_paged_lookup_mode("on") == PagedLookupMode::on &&
            paged_lookup_default == PagedLookupMode::off, "mode");
    paged::TokenArena arena(1U);
    paged::Slot slot(arena);
    require(slot.index().size_bytes() == 256U * 1024U, "index image is 256 KiB");
}

// Random streams with planted repeats. The query equals the set model always and the exhaustive scan whenever no set
// has evicted an entry.
void check_random_streams() {
    std::mt19937 random(3U);
    std::uint64_t queries = 0, hits = 0, exhaustive_checked = 0, exhaustive_hits = 0, evicted_streams = 0;
    for (std::uint32_t trial = 0; trial < 240U; ++trial) {
        Stream s;
        const std::uint32_t alphabet = trial % 3U == 0U ? 2U + trial % 5U : 40U + static_cast<std::uint32_t>(random() % 5000U);
        const std::uint32_t length = 20U + static_cast<std::uint32_t>(random() % 2500U);
        const auto probe = [&](std::uint32_t pending) {
            const std::uint32_t room = static_cast<std::uint32_t>(random() % 18U);
            const auto proposal = s.slot.propose(pending, room);
            check_sound(s.h, pending, room, proposal);
            check_equals(proposal, s.model.query(s.h, pending), "query equals the 4-way set model");
            ++queries;
            hits += proposal.match_length != 0U;
            if (!s.model.evicted) {
                const auto all = exhaustive(s.h, pending);
                check_equals(proposal, all, "without evictions the query equals the exhaustive longest / newest scan");
                ++exhaustive_checked;
                exhaustive_hits += all.length != 0U;
            }
        };
        while (s.h.size() < length) {
            if (s.h.size() > 40U && random() % 12U == 0U) {  // replay an earlier span, then ask for its next token
                const std::size_t from = random() % (s.h.size() - 8U), span = 3U + random() % 40U;
                std::size_t i = 0;
                for (; i < span && from + i + 1U < s.h.size(); ++i) s.append(s.h[from + i]);
                probe(s.h[from + i]);
            } else {
                s.append(static_cast<std::uint32_t>(random() % alphabet));
            }
            if (s.h.size() % 7U == 0U)
                probe(random() % 2U == 0U ? s.h[random() % s.h.size()] : static_cast<std::uint32_t>(random() % alphabet));
        }
        evicted_streams += s.model.evicted;
    }
    std::cout << "random streams: " << queries << " queries, " << hits << " hits, " << exhaustive_checked
              << " checked against the exhaustive scan (" << exhaustive_hits << " hits), " << evicted_streams
              << " streams with evictions\n";
    require(hits > 2000U && exhaustive_hits > 500U && evicted_streams > 20U, "random streams cover hits and evictions");
}

std::vector<std::uint32_t> unique_tokens(std::uint32_t first, std::uint32_t count) {
    std::vector<std::uint32_t> out(count);
    for (std::uint32_t i = 0; i < count; ++i) out[i] = first + i;
    return out;
}

void check_semantics() {
    // Tokens 1000.. are unique filler; X is a repeated 8-token span; A and B are different continuations.
    const auto X = unique_tokens(100U, 8U), A = unique_tokens(200U, 20U), B = unique_tokens(300U, 20U);
    const auto X5 = std::vector<std::uint32_t>(X.begin() + 3, X.end());  // last 5 of X
    const auto X6 = std::vector<std::uint32_t>(X.begin() + 2, X.end());  // last 6 of X
    const auto without_last = [](std::vector<std::uint32_t> v) {
        v.pop_back();
        return v;
    };
    for (std::uint32_t shift = 0; shift < 4U; ++shift) {  // every alignment of the sources against the index stride
        std::uint32_t filler = 1000U;
        const auto fill = [&](Stream& s, std::uint32_t count) {
            for (std::uint32_t i = 0; i < count; ++i) s.append(filler++);
        };
        {   // Tie on length: the newest source wins and its continuation is copied whole (no agreement with the older).
            Stream s;
            fill(s, 30U + shift);
            s.append(X);
            s.append(A);
            fill(s, 41U);
            s.append(X);
            s.append(B);
            fill(s, 50U);
            s.append(without_last(X));
            const auto p = s.slot.propose(X.back(), 15U);
            check_sound(s.h, X.back(), 15U, p);
            require(p.match_length == 8U && p.count == 15U && p.tokens[0] == B[0] && p.tokens[14] == B[14],
                "equal suffixes: the newest source is copied");
            check_equals(p, exhaustive(s.h, X.back()), "tie equals the exhaustive scan");
            // Cohort width bounds the copy: 15 up to 4 lanes, 7 at 8 lanes; a lane's own room bounds it further.
            for (const std::uint32_t lanes : {1U, 4U, 8U}) {
                std::vector<const paged::Slot*> slots(lanes, &s.slot);
                std::vector<std::uint32_t> pending(lanes, X.back()), room(lanes, 15U);
                room[0] = 3U;
                std::vector<Proposal> proposals(lanes);
                const auto retired = paged::propose_lanes(slots, pending, room, proposals);
                require(proposals[0].count == 3U, "a lane's room bounds its copy");
                for (std::uint32_t lane = 1; lane < lanes; ++lane)
                    require(proposals[lane].count == (lanes <= 4U ? 15U : 7U), "copy cap of the cohort width");
                require(retired.neural_count == 0U && retired.matched == (lanes == 64U ? ~0ULL : (1ULL << lanes) - 1U),
                    "every matched lane retires");
            }
        }
        {   // A longer suffix at an older source beats a shorter one at a newer source.
            Stream s;
            const auto lead = unique_tokens(500U, 4U);
            fill(s, 30U + shift);
            s.append(lead);
            s.append(X);
            s.append(A);
            fill(s, 37U);
            s.append(X);
            s.append(B);
            fill(s, 50U);
            s.append(lead);
            s.append(without_last(X));
            const auto p = s.slot.propose(X.back(), 15U);
            check_sound(s.h, X.back(), 15U, p);
            require(p.match_length == 12U && p.tokens[0] == A[0] && p.count == 15U, "the longest suffix wins over the newest");
            check_equals(p, exhaustive(s.h, X.back()), "longest equals the exhaustive scan");
        }
        {   // Minimum suffix: 5 matching tokens propose nothing, 6 propose.
            Stream s;
            fill(s, 30U + shift);
            s.append(X);
            s.append(A);
            fill(s, 50U);
            s.append(without_last(X5));
            require(s.slot.propose(X.back(), 15U).match_length == 0U && exhaustive(s.h, X.back()).length == 0U,
                "a 5-token suffix is below the minimum");
            Stream t;
            filler = 1000U;
            fill(t, 30U + shift);
            t.append(X);
            t.append(A);
            fill(t, 50U);
            t.append(without_last(X6));
            const auto p = t.slot.propose(X.back(), 15U);
            require(p.match_length == 6U && p.tokens[0] == A[0], "a 6-token suffix proposes");
            // The pending token is part of the suffix: another pending token has no match.
            require(t.slot.propose(X.back() + 1U, 15U).match_length == 0U, "the pending token is matched");
            require(t.slot.propose(X.back(), 0U).count == 0U, "no room, no copy");
        }
        {   // The copy stops at the committed tokens: a source near the end has a short continuation.
            Stream s;
            fill(s, 30U + shift);
            s.append(X);
            s.append(unique_tokens(600U, 3U));
            s.append(without_last(X));
            const auto p = s.slot.propose(X.back(), 15U);
            check_sound(s.h, X.back(), 15U, p);
            require(p.match_length == 8U && p.count == 10U && p.tokens[0] == 600U && p.tokens[3] == X[0],
                "the continuation is bounded by the committed tokens");
        }
    }
    // Short histories never read out of range.
    for (std::uint32_t n = 0; n < 12U; ++n) {
        Stream s;
        for (std::uint32_t i = 0; i < n; ++i) s.append(7U);
        const auto p = s.slot.propose(7U, 15U);
        check_sound(s.h, 7U, 15U, p);
        check_equals(p, exhaustive(s.h, 7U), "constant short history");
    }
}

void check_retirement() {
    Proposal proposals[5];
    proposals[0].count = 15U;
    proposals[2].count = 1U;
    proposals[3].count = 4U;
    const auto all = paged::retire_matched_lanes(proposals, 5U);
    require(all.matched == 0b01101U && all.neural_count == 2U && all.neural[0] == 1U && all.neural[1] == 4U,
        "matched lanes leave the neural batch");
    const auto strict = paged::retire_matched_lanes(proposals, 5U, 4U);
    require(strict.matched == 0b01001U && strict.neural_count == 3U && strict.neural[1] == 2U, "minimum copy to retire");
    const auto solo = paged::retire_matched_lanes(proposals + 1, 1U);
    require(solo.matched == 0U && solo.neural_count == 1U && solo.neural[0] == 0U, "a single stream without a match drafts neurally");
    require(paged::retire_matched_lanes(proposals, 1U).matched == 1U, "a single stream with a match retires");
}

void check_arena_and_rebuild() {
    paged::TokenArena arena(6U);
    std::mt19937 random(9U);
    std::vector<std::uint32_t> ha, hb;
    auto a = std::make_unique<paged::Slot>(arena);
    paged::Slot b(arena);
    for (std::uint32_t i = 0; i < 2500U; ++i) {  // interleaved growth: the page tables interleave
        ha.push_back(static_cast<std::uint32_t>(random() % 6U));
        hb.push_back(static_cast<std::uint32_t>(random() % 6U));
        require(a->append(ha.back()) && b.append(hb.back()), "arena append");
    }
    require(a->page_table().size() == 3U && a->page_table()[1] == 2U && b.page_table()[1] == 3U && arena.free_pages() == 0U,
        "slots interleave arena pages");
    for (std::uint32_t i = 0; i < 2500U; ++i)
        require(a->view().at(i) == ha[i] && b.view().at(i) == hb[i], "paged history returns each slot's tokens");
    for (std::uint32_t i = 0; i < 572U; ++i) require(b.append(1U), "fill the last page");
    require(b.size() == 3072U && !b.append(1U) && b.size() == 3072U, "a full arena refuses a token");
    // A truncated slot's index is the index of a slot that only ever saw the kept tokens.
    b.truncate(1800U);
    require(arena.free_pages() == 1U, "truncate releases whole pages");
    paged::TokenArena other(2U);
    paged::Slot fresh(other);
    for (std::uint32_t i = 0; i < 1800U; ++i) require(fresh.append(hb[i]), "fresh append");
    require(std::ranges::equal(b.index(), fresh.index()), "rebuilt index equals the incremental index");
    for (std::uint32_t pending = 0; pending < 6U; ++pending) {
        const auto x = b.propose(pending, 15U), y = fresh.propose(pending, 15U);
        require(x.count == y.count && x.match_length == y.match_length && x.source_end == y.source_end &&
                std::equal(x.tokens, x.tokens + x.count, y.tokens), "same proposal through different page tables");
    }
    a.reset();
    require(arena.free_pages() == 4U, "a destroyed slot returns its pages");
    bool threw = false;
    try {
        b.truncate(5000U);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    require(threw, "truncate past the end");
}

// 1 Mi tokens of low-entropy text (a small pool of stride-aligned phrases, so few distinct index entries) with one unique
// passage near the start: the passage is found from the very end of the history, about 1 Mi tokens later.
void check_million_reach() {
    paged::TokenArena arena(paged::kHistoryMaxPages + 8U);
    paged::Slot other(arena);
    paged::Slot slot(arena);
    std::vector<std::uint32_t> h;
    h.reserve(paged::kMaxHistory);
    std::mt19937 random(17U);
    std::vector<std::array<std::uint32_t, 16>> phrases(64U);
    for (auto& phrase : phrases)
        for (auto& token : phrase) token = 1000U + static_cast<std::uint32_t>(random() % 2000U);
    const auto passage = unique_tokens(500000U, 64U);
    const std::uint32_t planted = 1024U, tail = 19U;
    const auto push = [&](std::uint32_t token) {
        if (h.size() % 4096U == 0U && other.size() < 8U * 1024U)  // interleave another slot's pages
            for (std::uint32_t i = 0; i < 1024U; ++i) require(other.append(i), "other slot");
        require(slot.append(token), "1 Mi append");
        h.push_back(token);
    };
    while (h.size() < paged::kMaxHistory - tail) {
        if (h.size() == planted) {
            for (const auto token : passage) push(token);
            continue;
        }
        const auto& phrase = phrases[random() % phrases.size()];
        for (std::size_t i = 0; i < phrase.size() && h.size() < paged::kMaxHistory - tail; ++i) push(phrase[i]);
    }
    for (std::uint32_t i = 0; i < tail; ++i) push(passage[i]);
    require(slot.size() == paged::kMaxHistory && slot.page_table().size() == paged::kHistoryMaxPages, "1 Mi tokens, 1,024 pages");
    require(!slot.append(1U), "the history is bounded at 1 Mi tokens");
    bool interleaved = false;
    for (std::size_t i = 1; i < slot.page_table().size(); ++i) interleaved |= slot.page_table()[i] != slot.page_table()[0] + i;
    require(interleaved, "the 1 Mi history is read through a non-contiguous page table");
    require(slot.view().at(paged::kMaxHistory - 1U) == passage[tail - 1U] && slot.view().at(planted + 63U) == passage[63],
        "paged addressing at both ends");
    const std::uint32_t pending = passage[tail];
    const auto proposal = slot.propose(pending, 15U);
    check_sound(h, pending, 15U, proposal);
    const auto all = exhaustive(h, pending);
    require(all.length == tail + 1U && all.end == planted + tail, "the exhaustive scan finds the planted passage");
    check_equals(proposal, all, "the index finds a source ~1 Mi tokens back");
    require(proposal.count == 15U && proposal.tokens[0] == passage[tail + 1U] && proposal.tokens[14] == passage[tail + 15U],
        "15 tokens are copied from the passage");
    std::cout << "1 Mi reach: source end " << proposal.source_end << ", distance "
              << (paged::kMaxHistory - proposal.source_end) << " tokens, suffix " << proposal.match_length << ", copied "
              << proposal.count << '\n';
}

// 1 Mi tokens of high-entropy text (every trigram distinct): the index is a cache of the newest entries. Sources at
// several distances are queried; every proposal is sound and equals the set model, and retention by distance is
// reported (near sources are found, sources far beyond 262,144 tokens are not).
void check_million_retention() {
    Stream s(paged::kHistoryMaxPages);
    std::mt19937 random(23U);
    const std::uint32_t base = paged::kMaxHistory - 16U * 1024U;
    s.h.reserve(paged::kMaxHistory);
    for (std::uint32_t i = 0; i < base; ++i) s.append(static_cast<std::uint32_t>(random() % 150000U));
    const std::uint32_t distances[] = {2000U, 16000U, 64000U, 128000U, 262144U, 524288U, 900000U};
    constexpr std::uint32_t kQueries = 200U;
    double retention[std::size(distances)]{};
    for (std::size_t d = 0; d < std::size(distances); ++d) {
        std::uint32_t found = 0;
        const auto first = static_cast<std::uint32_t>(s.h.size()) - distances[d];
        for (std::uint32_t q = 0; q < kQueries; ++q) {
            const std::uint32_t end = first - q * 24U;  // disjoint source spans, from `distance` to distance + ~7,000 back
            for (std::uint32_t i = 11U; i != 0U; --i) s.append(s.h[end - i]);  // an 12-token suffix, the last one pending
            const std::uint32_t pending = s.h[end];
            const auto proposal = s.slot.propose(pending, 15U);
            check_sound(s.h, pending, 15U, proposal);
            check_equals(proposal, s.model.query(s.h, pending), "1 Mi query equals the set model");
            if (proposal.match_length != 0U) {
                require(proposal.source_end == end && proposal.match_length >= 12U, "the found source is the planted one");
                ++found;
            }
            if (q % 50U == 0U) {  // what a full index would return: the exhaustive scan always has the source
                const auto all = exhaustive(s.h, pending);
                require(all.end == end && all.length >= 12U, "exhaustive scan finds the planted source");
            }
        }
        retention[d] = static_cast<double>(found) / kQueries;
        std::cout << "1 Mi retention: distance " << distances[d] << " tokens: " << found << " / " << kQueries << '\n';
    }
    require(s.h.size() <= paged::kMaxHistory && s.h.size() > paged::kMaxHistory - 8192U, "history stays within 1 Mi");
    require(retention[0] == 1.0 && retention[1] >= 0.97, "near sources are retained");
    require(retention[2] > retention[4] && retention[4] > retention[6] && retention[6] <= 0.02,
        "retention falls with distance: the 256 KiB index is a cache of the newest entries");
}

}  // namespace

int main() {
    try {
        check_constants();
        check_random_streams();
        check_semantics();
        check_retirement();
        check_arena_and_rebuild();
        check_million_reach();
        check_million_retention();
    } catch (const std::exception& error) {
        std::cerr << "FAIL device_paged_lookup_tests: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS device_paged_lookup_tests\n";
    return 0;
}

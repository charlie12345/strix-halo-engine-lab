// Host tests of strix/pair/expert_residency.hpp and the resident slot stages of strix/pair/split_plan.hpp:
// - ranges by rate are contiguous, cover the bank once, owner() agrees with owns(); empty ranks allowed;
// - owned_slots partitions the slots of a route over the ranks;
// - split-weight expert parallelism is bitwise the one-rank combine: each rank computes only the slots of the experts it
//   keeps, the slot rows are exchanged unreduced, every rank combines all slots in the row's ascending-id order (FP32
//   steps acc = acc + w * raw) == one rank computing every slot, on every rank;
// - the hypergeometric count: mass 1, mean T K / E, a whole-bank draw is deterministic, E[max] of a 10-of-512 route
//   over two halves = 6.23 slots;
// - split_plan prices a resident stage above the count split (route imbalance), refuses a malformed resident stage or
//   more than two ranks, and split weights make the single form inadmissible.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "strix/pair/expert_residency.hpp"
#include "strix/pair/split_plan.hpp"

namespace experts = strix::pair::experts;
namespace split = strix::pair::split;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}
template <class F>
static bool throws(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static void test_ranges() {
    const std::vector<double> equal{200.0, 200.0}, skew{213.0, 180.0};
    const auto a = experts::Residency::by_rates(512U, equal);
    check(a.ranks() == 2U && a.experts() == 512U && a.first(0U) == 0U && a.end(0U) == 256U && a.end(1U) == 512U,
          "equal rates: halves [0,256) [256,512)");
    const auto b = experts::Residency::by_rates(512U, skew);
    check(b.count(0U) + b.count(1U) == 512U && b.count(0U) > b.count(1U), "faster rank keeps more experts");
    bool agree = true;
    for (std::uint32_t e = 0; e < 512U; ++e)
        for (std::uint32_t r = 0; r < 2U; ++r) agree = agree && ((b.owner(e) == r) == b.owns(r, e));
    check(agree, "owner() == owns() for every id");
    const auto c = experts::Residency::from_bounds({0U, 0U, 7U, 7U});
    check(c.owner(0U) == 1U && c.owner(6U) == 1U && c.count(0U) == 0U && c.count(2U) == 0U, "empty ranks own nothing");
    check(throws([&] { (void)c.owner(7U); }), "id outside the bank throws");
    check(throws([] { (void)experts::Residency::from_bounds({0U, 5U, 3U}); }), "decreasing bounds refused");
    check(throws([] { (void)experts::Residency::from_bounds({1U, 5U}); }), "bounds not from 0 refused");
}

// One row's combine as the one-rank engine runs it: the row's slots in ascending expert id, acc = acc + w * raw (FP32).
static void combine(const std::vector<std::uint32_t>& ids, const std::vector<float>& w, const std::vector<float>& raw,
                    std::uint32_t rows, std::uint32_t top_k, std::uint32_t width, std::vector<float>& out) {
    out.assign(std::size_t{rows} * width, 0.0f);
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::vector<std::uint32_t> order(top_k);
        for (std::uint32_t k = 0; k < top_k; ++k) order[k] = r * top_k + k;
        std::sort(order.begin(), order.end(), [&](std::uint32_t x, std::uint32_t y) { return ids[x] < ids[y]; });
        for (std::uint32_t i = 0; i < width; ++i) {
            float acc = 0.0f;
            for (const auto slot : order) {
                const float prod = w[slot] * raw[std::size_t{slot} * width + i];
                acc = acc + prod;
            }
            out[std::size_t{r} * width + i] = acc;
        }
    }
}

static float expert_value(std::uint32_t expert, std::uint32_t row, std::uint32_t i) {
    // A deterministic "expert output" with mixed magnitudes, so the FP32 sum order matters.
    const float s = std::sin(static_cast<float>(expert * 131U + row * 17U + i) * 0.37f);
    return s * std::ldexp(1.0f, static_cast<int>((expert + i) % 23U) - 11);
}

static void test_split_combine_bitwise() {
    std::mt19937 rng(1130U);
    const std::uint32_t bank = 512U, top_k = 10U, width = 64U;
    for (const auto& bounds : {std::vector<std::uint32_t>{0U, 256U, 512U}, std::vector<std::uint32_t>{0U, 301U, 512U},
                               std::vector<std::uint32_t>{0U, 0U, 512U}}) {
        const auto keep = experts::Residency::from_bounds(bounds);
        for (const std::uint32_t rows : {1U, 3U, 16U}) {
            std::vector<std::uint32_t> ids;
            std::vector<float> w;
            for (std::uint32_t r = 0; r < rows; ++r) {
                std::vector<std::uint32_t> pick(bank);
                for (std::uint32_t e = 0; e < bank; ++e) pick[e] = e;
                std::shuffle(pick.begin(), pick.end(), rng);
                for (std::uint32_t k = 0; k < top_k; ++k) {  // router order (not sorted)
                    ids.push_back(pick[k]);
                    w.push_back(std::uniform_real_distribution<float>(0.01f, 0.4f)(rng));
                }
            }
            const std::size_t slots = ids.size();
            std::vector<float> one(slots * width);
            for (std::size_t s = 0; s < slots; ++s)
                for (std::uint32_t i = 0; i < width; ++i)
                    one[s * width + i] = expert_value(ids[s], static_cast<std::uint32_t>(s / top_k), i);
            std::vector<float> ref;
            combine(ids, w, one, rows, top_k, width, ref);
            // Each rank computes its own slots into its buffer (others left NaN: never read unless exchanged).
            std::vector<std::vector<float>> buf(2U, std::vector<float>(slots * width, std::nanf("")));
            std::size_t covered = 0;
            for (std::uint32_t rank = 0; rank < 2U; ++rank) {
                const auto mine = experts::owned_slots(keep, rank, ids, top_k);
                covered += mine.size();
                for (const auto s : mine)
                    for (std::uint32_t i = 0; i < width; ++i) buf[rank][std::size_t{s} * width + i] = expert_value(ids[s], s / top_k, i);
            }
            check(covered == slots, "owned_slots partitions the slots");
            // Exchange: every rank receives the peer's slot rows (the slots its peer keeps), then combines all.
            for (std::uint32_t rank = 0; rank < 2U; ++rank) {
                auto joined = buf[rank];
                for (const auto s : experts::owned_slots(keep, 1U - rank, ids, top_k))
                    std::memcpy(&joined[std::size_t{s} * width], &buf[1U - rank][std::size_t{s} * width], width * sizeof(float));
                std::vector<float> out;
                combine(ids, w, joined, rows, top_k, width, out);
                check(std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) == 0, "split combine == one rank, bitwise");
            }
        }
    }
}

static void test_count_law() {
    double mass = 0.0, mean = 0.0;
    for (std::uint32_t x = 0; x <= 10U; ++x) {
        const double p = experts::hypergeometric_pmf(512U, 256U, 10U, x);
        mass += p;
        mean += p * x;
    }
    check(std::fabs(mass - 1.0) < 1e-12 && std::fabs(mean - 5.0) < 1e-9, "pmf mass 1, mean T K / E");
    check(experts::hypergeometric_pmf(512U, 300U, 512U, 300U) > 1.0 - 1e-9, "whole-bank draw: count = owned");
    const double emax = experts::expected_max2(512U, 256U, 10U, [](std::uint32_t x) { return x; },
                                               [](std::uint32_t x) { return x; });
    std::printf("E[max slots] 10 of 512 over two halves = %.4f\n", emax);
    check(emax > 6.2 && emax < 6.26, "E[max] of a 10-of-512 route over two halves ~ 6.23");
    check(throws([] { (void)experts::hypergeometric_pmf(10U, 11U, 2U, 1U); }), "owned > bank refused");
}

static split::Stage slot_stage(bool resident) {
    split::Stage s;
    s.name = "experts";
    s.axis = split::Axis::slots;
    s.units = 10U;
    s.pool = 512U;
    s.bytes = 6.7e6;
    s.join = split::Join::slots;
    s.join_bytes_per_row = 4096.0;
    s.resident = resident;
    return s;
}

static void test_plan_pricing() {
    const std::vector<double> rates{200e6, 200e6};  // bytes per ms
    const split::Costs c{rates, strix::pair::tp::TripCost{0.04, 0.0}, 0.0, false, false};
    const split::Pass decode{};
    const std::vector<split::Stage> free_slots{slot_stage(false)}, kept_slots{slot_stage(true)};
    const auto a = split::tensor(free_slots, decode, c);
    const auto b = split::tensor(kept_slots, decode, c);
    const double slot_ms = 6.7e6 / 200e6;
    check(std::fabs(a.compute_ms - 5.0 * slot_ms) < 1e-9, "whole-model ranks: 5 + 5 slots");
    const double emax = experts::expected_max2(512U, 256U, 10U, [](std::uint32_t x) { return x; },
                                               [](std::uint32_t x) { return x; });
    check(std::fabs(b.compute_ms - emax * slot_ms) < 1e-9, "resident: E[max] slots");
    check(b.trips == 1U && b.exact && std::fabs(b.rank_bytes[0] - 5.0 * 6.7e6) < 1.0, "resident: one exact trip, expected bytes");
    // A whole-bank pass (prefill) is deterministic: each rank computes exactly its kept experts.
    const split::Pass window{split::Regime::prefill, 4096U, 1U};
    const auto w = split::tensor(kept_slots, window, c);
    check(std::fabs(w.compute_ms - 256.0 * slot_ms) < 1e-6, "resident whole-bank window: 256 slots per rank");
    auto bad = slot_stage(true);
    bad.join = split::Join::gather;
    check(throws([&] { (void)split::tensor(std::vector<split::Stage>{bad}, decode, c); }), "resident without slots join refused");
    const split::Costs three{{200e6, 200e6, 200e6}, strix::pair::tp::TripCost{0.04, 0.0}, 0.0, false, false};
    check(throws([&] { (void)split::tensor(kept_slots, decode, three); }), "resident over three ranks refused");
    const split::Costs one{{200e6}, strix::pair::tp::TripCost{0.04, 0.0}, 0.0, false, true};
    check(std::fabs(split::tensor(kept_slots, decode, one).compute_ms - 10.0 * slot_ms) < 1e-9, "one rank keeps every slot");
    // Split weights: the single form is not admissible even when it is the cheapest.
    split::Costs slow = c;
    slow.link = strix::pair::tp::TripCost{50.0, 0.0};
    const auto p0 = split::plan(kept_slots, decode, slow);
    check(p0.chosen.form == split::Form::single, "whole model, slow link: single");
    slow.split_weights = true;
    const auto p1 = split::plan(kept_slots, decode, slow);
    check(!p1.single.admissible && p1.chosen.form != split::Form::single, "split weights: single inadmissible");
}

int main() {
    test_ranges();
    test_split_combine_bitwise();
    test_count_law();
    test_plan_pricing();
    std::printf("%s: expert residency + resident slot plan (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}

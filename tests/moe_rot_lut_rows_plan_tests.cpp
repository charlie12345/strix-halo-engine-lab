// Launch plan of the grouped rot-lut routed rows (strix/moe_rot_lut_rows_plan.hpp): the row counts a step takes, the
// 32-pair passes that tile an expert's pairs for any row count (a wide cohort above 32 rows included), and the grids
// and scratch of a step. The kernels are checked on the device by strix-hip-moe-rot-lut-rows-probe-tests; this is
// the host model of their pass loop and of the launcher's geometry.
#include "strix/moe_rot_lut_rows_plan.hpp"

#include <cstdint>
#include <iostream>
#include <vector>

namespace {

namespace rows = strix::moe_rot_lut_rows;

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

void test_row_counts() {
    for (const std::size_t n : {2U, 4U, 8U}) check(rows::row_count_refusal(n, false) == nullptr, "an R2 / R4 / R8 window is taken");
    for (const std::size_t n : {0U, 1U, 3U, 5U, 6U, 7U, 9U, 16U, 32U, 64U})
        check(rows::row_count_refusal(n, false) != nullptr, "another window keeps the incumbent union");
    bool cohort = true;
    for (std::size_t n = 4U; n <= 128U; ++n) cohort = cohort && rows::row_count_refusal(n, true) == nullptr;
    check(cohort, "every cohort union of 4 .. 128 rows is taken, the ones above 32 rows included");
    for (const std::size_t n : {0U, 1U, 2U, 3U, 129U, 256U})
        check(rows::row_count_refusal(n, true) != nullptr, "a cohort union outside 4 .. 128 rows keeps the incumbent union");
    static_assert(rows::row_count_refusal(48U, true) == nullptr && rows::row_count_refusal(64U, true) == nullptr &&
                  rows::row_count_refusal(128U, true) == nullptr);
}

void test_passes() {
    static_assert(rows::passes(0U) == 0U && rows::passes(1U) == 1U && rows::passes(32U) == 1U && rows::passes(33U) == 2U &&
                  rows::passes(64U) == 2U && rows::passes(65U) == 3U && rows::passes(128U * 16U) == 64U);
    static_assert(rows::pass(40U, 0U).first == 0U && rows::pass(40U, 0U).count == 32U && rows::pass(40U, 1U).first == 32U &&
                  rows::pass(40U, 1U).count == 8U && rows::pass(40U, 2U).count == 0U);
    // The passes of an expert cover its pairs once, in list order, each with at most one pair per lane.
    bool tiled = true;
    for (std::uint32_t pairs = 0; pairs <= 128U * 16U; ++pairs) {
        std::uint32_t next = 0;
        for (std::uint32_t p = 0; p < rows::passes(pairs); ++p) {
            const auto pass = rows::pass(pairs, p);
            tiled = tiled && pass.first == next && pass.count != 0U && pass.count <= rows::kPass &&
                    (pass.count == rows::kPass || p + 1U == rows::passes(pairs));
            next += pass.count;
        }
        tiled = tiled && next == pairs && rows::pass(pairs, rows::passes(pairs)).count == 0U;
    }
    check(tiled, "the passes tile every pair count exactly once");
}

// The kernel's ownership loop on a union plan (touched list, per-expert offsets, pair lists): every (row, slot) pair
// of the step is stored by exactly one (expert block, pass, lane), for every row count.
struct Plan {
    std::vector<std::uint32_t> touched, offsets, pairs;
};
Plan plan_of(std::uint32_t R, std::uint32_t K, std::uint32_t E, std::uint32_t seed) {
    std::vector<std::vector<std::uint32_t>> lists(E);
    std::uint32_t state = seed * 2654435761U + 1U;
    for (std::uint32_t r = 0; r < R; ++r) {
        std::vector<bool> used(E, false);
        for (std::uint32_t s = 0; s < K; ++s) {
            std::uint32_t e;
            do {
                state = state * 1664525U + 1013904223U;
                e = (state >> 8U) % E;
            } while (used[e]);  // a row routes K distinct experts
            used[e] = true;
            lists[e].push_back(r * K + s);
        }
    }
    Plan p;
    p.offsets.assign(E + 1U, 0U);
    for (std::uint32_t e = 0; e < E; ++e) {
        if (!lists[e].empty()) p.touched.push_back(e);
        p.offsets[e + 1U] = p.offsets[e] + static_cast<std::uint32_t>(lists[e].size());
        p.pairs.insert(p.pairs.end(), lists[e].begin(), lists[e].end());
    }
    return p;
}

void test_ownership() {
    struct Case {
        std::uint32_t R, K, E;
    };
    bool once = true, grid_fits = true, wide_passes = false;
    for (const Case c : {Case{1U, 8U, 48U}, {2U, 8U, 48U}, {8U, 8U, 48U}, {16U, 8U, 48U}, {32U, 8U, 48U}, {33U, 8U, 48U},
                         {40U, 8U, 8U}, {48U, 8U, 48U}, {64U, 8U, 48U}, {64U, 8U, 256U}, {96U, 8U, 24U}, {128U, 8U, 12U},
                         {128U, 8U, 256U}, {128U, 16U, 16U}, {7U, 4U, 16U}, {5U, 1U, 4U}})
        for (std::uint32_t seed = 0; seed < 3U; ++seed) {
            const auto plan = plan_of(c.R, c.K, c.E, seed);
            const auto step = rows::fused_step(2048U, 512U, c.E, c.K, c.R, c.R);
            grid_fits = grid_fits && plan.touched.size() <= step.project.y && plan.touched.size() <= step.down.y;
            std::vector<std::uint32_t> stored(std::size_t{c.R} * c.K, 0U);
            for (std::uint32_t y = 0; y < step.project.y; ++y) {   // blockIdx.y of the gate / up and the down launch
                if (y >= plan.touched.size()) continue;            // blockIdx.y >= summary->touched
                const auto expert = plan.touched[y];
                const auto begin = plan.offsets[expert], end = plan.offsets[expert + 1U];
                std::uint32_t walks = 0;
                for (auto first = begin; first < end; first += rows::kPass, ++walks) {
                    const std::uint32_t count = end - first < rows::kPass ? end - first : rows::kPass;
                    const auto pass = rows::pass(end - begin, walks);
                    once = once && pass.first == first - begin && pass.count == count;
                    for (std::uint32_t lane = 0; lane < 32U; ++lane)
                        if (lane < count) ++stored[plan.pairs[first + lane]];
                }
                once = once && walks == rows::passes(end - begin);
                wide_passes = wide_passes || walks > 1U;
            }
            for (const auto n : stored) once = once && n == 1U;
        }
    check(once, "every pair of a step is stored by exactly one pass and lane, for 1 .. 128 rows");
    check(grid_fits, "the expert grid covers every touched expert");
    check(wide_passes, "the cases include experts walked in more than one pass");
}

void test_step() {
    // Qwen-shaped layer: the block grids do not move with the row count; only the row axes and the scratch do.
    constexpr auto r32 = rows::fused_step(2048U, 512U, 256U, 8U, 32U, 32U), r128 = rows::fused_step(2048U, 512U, 256U, 8U, 128U, 128U);
    static_assert(r32.project.x == 64U && r32.down.x == 32U && r32.commit.x == 8U && r32.stage_hidden.x == 8U && r32.stage_slots.x == 2U);
    static_assert(r32.project.x == r128.project.x && r32.down.x == r128.down.x && r32.commit.x == r128.commit.x);
    static_assert(r32.project.y == 256U && r128.project.y == 256U && r32.down == rows::Grid{32U, 256U} && r128.down == r32.down);
    static_assert(r32.launches == 5U && r128.launches == r32.launches);
    static_assert(r128.stage_hidden.y == 128U && r128.stage_slots.y == 1024U && r128.commit.y == 128U && r128.pairs == 1024U);
    static_assert(r128.out_floats == 4U * r32.out_floats && r128.code_words == 4U * r32.code_words && r128.scales == 4U * r32.scales);
    // The scratch covers both input stages: `active` hidden rows of H and active x K activation rows of I.
    static_assert(r32.code_words == 256U * 128U && r32.scales == 256U * 2U && r32.out_floats == 256U * 2048U);
    constexpr auto narrow = rows::fused_step(2048U, 256U, 16U, 1U, 4U, 8U);  // the hidden stage is the larger one
    static_assert(narrow.code_words == 4U * 512U && narrow.scales == 4U * 8U && narrow.commit.y == 8U && narrow.stage_hidden.y == 4U);
    // Fewer pairs than experts: the expert grid is the pair count.
    static_assert(rows::fused_step(2048U, 512U, 256U, 8U, 2U, 2U).project.y == 16U);
    // Ragged widths round the block grids up.
    constexpr auto ragged = rows::fused_step(1280U, 768U, 16U, 4U, 7U, 7U);
    static_assert(ragged.project.x == 96U && ragged.down.x == 20U && ragged.commit.x == 5U && ragged.stage_slots.y == 28U);
    check(true, "step geometry");
}

}  // namespace

int main() {
    test_row_counts();
    test_passes();
    test_ownership();
    test_step();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "moe rot-lut rows plan: ok\n";
    return 0;
}

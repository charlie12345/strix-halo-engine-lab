// Host unit tests for 15-slot VerifyWidthOptimizer (include/strix/spec/verify_width_optimizer.hpp).
#include "strix/spec/verify_width_optimizer.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool near(double a, double b, double tol = 1e-9) { return std::abs(a - b) <= tol; }

void test_survival_matches_legacy_mtp_schedule() {
    using namespace strix::spec;
    const LogisticSurvivalModel model;
    for (std::uint32_t step = 0U; step < 3U; ++step) {
        for (const float p1 : {0.15F, 0.50F, 0.85F, 0.98F}) {
            for (const float p2 : {0.01F, 0.08F, 0.25F}) {
                if (p2 > p1) continue;
                const double legacy = MtpDraftSchedule::survival(model.bias, step, p1, p2);
                const double generalized = model.step_survival(step, p1, p2);
                check(near(legacy, generalized, 1e-12),
                      "LogisticSurvivalModel matches MtpDraftSchedule::survival on steps 0..2");
            }
        }
    }
    // With positive tail_step_slope, deeper slots decay monotonically for equal confidence.
    LogisticSurvivalModel decaying;
    decaying.tail_step_slope = 0.05;
    double prev = decaying.step_survival(2U, 0.9F, 0.05F);
    for (std::uint32_t step = 3U; step < kVerifyOptMaxDepth; ++step) {
        const double cur = decaying.step_survival(step, 0.9F, 0.05F);
        check(cur < prev && cur > 0.0 && cur < 1.0, "deep-slot tail decay is strictly decreasing");
        prev = cur;
    }
}

void test_online_ema_piecewise_cost_model() {
    using namespace strix::spec;

    OnlineStepCostModel::Config cfg;
    cfg.ema_alpha = 0.05;
    OnlineStepCostModel model(cfg);

    check(model.bucket_for_rows(1U) == 1U && model.bucket_for_rows(3U) == 4U &&
              model.bucket_for_rows(15U) == 16U && model.bucket_for_rows(24U) == 24U &&
              model.bucket_for_rows(64U) == 64U && model.bucket_for_rows(100U) == 64U,
          "width buckets snap upward and clamp to max bucket");

    // First observation initializes anchor directly; subsequent observations smooth with alpha = 0.05.
    model.observe_verify_ms(8U, 0U, 10.0);
    check(near(model.predict_verify_ms(8U, 0U), 10.0), "first observation seeds anchor directly");
    model.observe_verify_ms(8U, 0U, 12.0);
    check(near(model.predict_verify_ms(8U, 0U), 10.1), "second observation applies alpha=0.05 EMA");
    check(model.verify_samples(8U, 0U) == 2ULL, "sample counter increments");

    // Seed piecewise context anchors for bucket M=16: ctx=0 -> 14.0ms, ctx=16 -> 18.0ms, ctx=64 -> 30.0ms, ctx=256 -> 78.0ms.
    model.seed_verify_ms(16U, 0U, 14.0);
    model.seed_verify_ms(16U, 4U, 15.0);
    model.seed_verify_ms(16U, 16U, 18.0);
    model.seed_verify_ms(16U, 64U, 30.0);
    model.seed_verify_ms(16U, 256U, 78.0);

    // Midpoint interpolation between ctx=16 (18.0) and ctx=64 (30.0) at ctx=40 -> 24.0.
    check(near(model.predict_verify_ms(16U, 40U), 24.0, 1e-9), "piecewise linear interpolation across ctx_blocks");
    // Extrapolation above top anchor ctx=256 (slope = (78 - 30)/(256 - 64) = 0.25 ms/block): ctx=356 -> 103.0.
    check(near(model.predict_verify_ms(16U, 356U), 103.0, 1e-9), "linear extrapolation above top ctx anchor");

    // Invalid observations are ignored safely.
    const double before = model.predict_verify_ms(16U, 0U);
    model.observe_verify_ms(16U, 0U, -1.0);
    model.observe_verify_ms(16U, 0U, 0.0);
    model.observe_verify_ms(16U, 0U, std::numeric_limits<double>::quiet_NaN());
    check(near(model.predict_verify_ms(16U, 0U), before), "invalid verify observations are ignored");

    // Draft and overhead EMA tracking.
    model.observe_draft_ms(2.0);
    model.observe_draft_ms(4.0);
    check(near(model.draft_ema_ms(), 2.1), "draft EMA tracks with alpha=0.05");
    model.observe_overhead_ms(0.5);
    check(near(model.predict_round_ms(16U, 40U), 24.0 + 2.1 + 0.5, 1e-9),
          "predict_round_ms combines verify + draft + overhead");
}

void test_solo_15_slot_dinkelbach() {
    using namespace strix::spec;

    OnlineStepCostModel::Config cfg;
    cfg.prior_base_ms = 10.0;
    cfg.prior_per_row_ms = 0.5;
    cfg.prior_per_ctx_block_ms = 0.02;
    cfg.prior_draft_ms = 1.5;
    OnlineStepCostModel cost(cfg);
    // Make every row width 1..16 distinct so bucket snapping doesn't mask fine-grained optimum checks.
    // Use standard buckets (1,2,4,8,12,16) for realistic hardware tile test first.
    VerifyWidthOptimizer opt(cost);

    // High-confidence 15-slot boilerplate span should select full depth 15 (16 verify rows).
    LaneDraftCandidates strong;
    strong.count = 15U;
    for (std::uint32_t j = 0U; j < 15U; ++j) {
        strong.p1[j] = 0.995F;
        strong.p2[j] = 0.002F;
    }
    const auto d_strong = opt.optimize_solo(strong, 2U);
    check(d_strong.draft_count == 15U && d_strong.verify_rows == 16U,
          "high-confidence 15-slot span selects full depth 15");
    check(d_strong.expected_tokens > 6.5 && d_strong.dinkelbach_iters >= 1U && d_strong.dinkelbach_iters <= 6U,
          "Dinkelbach converges rapidly on 15-slot span");

    // Very weak span should collapse to depth 0 (or minimal depth).
    LaneDraftCandidates weak;
    weak.count = 15U;
    for (std::uint32_t j = 0U; j < 15U; ++j) {
        weak.p1[j] = 0.08F;
        weak.p2[j] = 0.07F;
    }
    const auto d_weak = opt.optimize_solo(weak, 2U);
    check(d_weak.draft_count < d_strong.draft_count && d_weak.draft_count <= 2U,
          "low-confidence span collapses verify width");

    // Randomized exactness proof: Dinkelbach matches brute-force argmax_{d in 0..15} E(d)/T(d) across 300 cases.
    std::mt19937 rng(0xC4B05U);
    std::uniform_real_distribution<float> p_dist(0.05F, 0.99F);
    std::uniform_real_distribution<float> r_dist(0.01F, 0.95F);
    std::uniform_int_distribution<std::uint32_t> ctx_dist(0U, 256U);
    for (int tc = 0; tc < 300; ++tc) {
        LaneDraftCandidates cand;
        cand.count = 15U;
        for (std::uint32_t j = 0U; j < 15U; ++j) {
            cand.p1[j] = p_dist(rng);
            cand.p2[j] = cand.p1[j] * r_dist(rng);
        }
        const std::uint32_t ctx = ctx_dist(rng);
        const auto sol = opt.optimize_solo(cand, ctx);

        // Brute force E(d)/T(d) over d = 0..15.
        double best_rate = -1.0;
        double cum = 1.0;
        double exp_tok = 1.0;
        for (std::uint32_t d = 0U; d <= 15U; ++d) {
            if (d > 0U) {
                cum *= opt.survival_model().step_survival(d - 1U, cand.p1[d - 1U], cand.p2[d - 1U]);
                exp_tok += cum;
            }
            const double t = cost.predict_round_ms(1U + d, ctx);
            const double rate = exp_tok / t;
            if (rate > best_rate) best_rate = rate;
        }
        check(near(sol.tokens_per_ms, best_rate, 1e-10),
              "solo 15-slot Dinkelbach achieves global fractional optimum");
        if (failures != 0) break;
    }
}

void test_joint_cohort_dinkelbach() {
    using namespace strix::spec;

    OnlineStepCostModel::Config cfg;
    cfg.prior_base_ms = 12.0;
    cfg.prior_per_row_ms = 0.7;
    cfg.prior_per_ctx_block_ms = 0.01;
    cfg.prior_draft_ms = 1.8;
    OnlineStepCostModel cost(cfg);
    VerifyWidthOptimizer opt(cost);

    // 1. C = 1 cohort reduces identically to solo 15-slot Dinkelbach.
    LaneDraftCandidates solo_c;
    solo_c.count = 15U;
    for (std::uint32_t j = 0U; j < 15U; ++j) {
        solo_c.p1[j] = std::max(0.2F, 0.96F - 0.05F * static_cast<float>(j));
        solo_c.p2[j] = 0.03F;
    }
    const auto solo_res = opt.optimize_solo(solo_c, 8U);
    const std::array<LaneDraftCandidates, 1> one_lane{solo_c};
    const auto cohort1_res = opt.optimize_cohort(one_lane, 8U, 16U);
    check(cohort1_res.lanes == 1U && cohort1_res.total_drafts == solo_res.draft_count &&
              cohort1_res.lane_drafts[0] == solo_res.draft_count &&
              near(cohort1_res.tokens_per_ms, solo_res.tokens_per_ms, 1e-12),
          "C=1 cohort Dinkelbach matches solo Dinkelbach identically");

    // 2. Heterogeneous C = 4 cohort: 2 confident code lanes + 2 uncertain prose lanes.
    // Exhaustively enumerate ALL (d0, d1, d2, d3) in [0..5]^4 to prove global optimality.
    std::array<LaneDraftCandidates, 4> c4{};
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        c4[i].count = 5U;
        c4[i].max_admitted = 5U;
        const bool confident = (i < 2U);
        for (std::uint32_t j = 0U; j < 5U; ++j) {
            c4[i].p1[j] = confident ? 0.97F : 0.22F;
            c4[i].p2[j] = confident ? 0.01F : 0.19F;
        }
    }
    const auto sol_c4 = opt.optimize_cohort(c4, 4U, 24U);
    check(sol_c4.lane_drafts[0] > sol_c4.lane_drafts[2] && sol_c4.lane_drafts[1] > sol_c4.lane_drafts[3],
          "rag-packed C=4 allocates strictly more drafts to confident lanes than uncertain lanes");

    // Compute survival tables for exhaustive brute-force verification over 6^4 = 1296 tuples.
    std::array<std::array<double, 6>, 4> pref{};
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        pref[i][0] = 0.0;
        double cum = 1.0;
        for (std::uint32_t j = 0U; j < 5U; ++j) {
            cum *= opt.survival_model().step_survival(j, c4[i].p1[j], c4[i].p2[j]);
            pref[i][j + 1U] = pref[i][j] + cum;
        }
    }
    double brute_best_rate = -1.0;
    for (std::uint32_t d0 = 0U; d0 <= 5U; ++d0)
        for (std::uint32_t d1 = 0U; d1 <= 5U; ++d1)
            for (std::uint32_t d2 = 0U; d2 <= 5U; ++d2)
                for (std::uint32_t d3 = 0U; d3 <= 5U; ++d3) {
                    const std::uint32_t m = 4U + d0 + d1 + d2 + d3;
                    if (m > 24U) continue;
                    const double exp_tok = 4.0 + pref[0][d0] + pref[1][d1] + pref[2][d2] + pref[3][d3];
                    const double rate = exp_tok / cost.predict_round_ms(m, 4U);
                    if (rate > brute_best_rate) brute_best_rate = rate;
                }
    check(near(sol_c4.tokens_per_ms, brute_best_rate, 1e-10),
          "Joint Multi-Span Cohort Dinkelbach matches exhaustive global optimum on C=4");

    // 3. C = 8 rag-packed cohort with allowed_total_rows in {16, 24} and per-lane cap 5.
    std::array<LaneDraftCandidates, 8> c8{};
    for (std::uint32_t i = 0U; i < 8U; ++i) {
        c8[i].count = 7U;
        c8[i].max_admitted = 5U;
        const bool hot = (i < 4U);
        for (std::uint32_t j = 0U; j < 7U; ++j) {
            c8[i].p1[j] = hot ? 0.96F : 0.30F;
            c8[i].p2[j] = hot ? 0.02F : 0.22F;
        }
    }
    const std::array<std::uint32_t, 2> buckets{16U, 24U};
    const auto sol_c8 = opt.optimize_cohort(c8, 4U, 32U, buckets);
    check(sol_c8.total_verify_rows == 16U || sol_c8.total_verify_rows == 24U,
          "C=8 cohort respects allowed hardware width buckets {16, 24}");
    std::uint32_t sum_d = 0U;
    for (std::uint32_t i = 0U; i < 8U; ++i) {
        check(sol_c8.lane_drafts[i] <= 5U, "C=8 per-lane draft cap respected");
        sum_d += sol_c8.lane_drafts[i];
    }
    check(sum_d == sol_c8.total_drafts && 8U + sum_d == sol_c8.total_verify_rows,
          "C=8 rag-packed sum(d_i) + C == M*");
    // Compare against uniform d=1 (M=16) to verify rag-packing beats uniform allocation.
    double uniform_exp = 8.0;
    for (std::uint32_t i = 0U; i < 8U; ++i)
        uniform_exp += opt.survival_model().step_survival(0U, c8[i].p1[0], c8[i].p2[0]);
    const double uniform_rate = uniform_exp / cost.predict_round_ms(16U, 4U);
    check(sol_c8.tokens_per_ms > uniform_rate,
          "C=8 rag-packed variable d_i strictly beats uniform d=1 on heterogeneous lanes");
}

void test_solo_micro_tree_trigger() {
    using namespace strix::spec;

    VerifyWidthOptimizer opt;
    LaneDraftCandidates cand;
    cand.count = 8U;
    // Step 0: confident (margin = log(0.95/0.02) = 3.86 >= 1.4)
    cand.p1[0] = 0.95F;
    cand.p2[0] = 0.02F;
    // Step 1: eligible pivot (margin = log(0.55/0.25) = 0.788 < 1.4, mass = 0.80 > 0.65)
    cand.p1[1] = 0.55F;
    cand.p2[1] = 0.25F;
    // Step 2: HIGHER entropy eligible pivot (margin = log(0.45/0.35) = 0.251 < 1.4, mass = 0.80 > 0.65)
    cand.p1[2] = 0.45F;
    cand.p2[2] = 0.35F;
    // Step 3: diffuse, ineligible (mass = 0.40 <= 0.65)
    cand.p1[3] = 0.22F;
    cand.p2[3] = 0.18F;
    for (std::uint32_t j = 4U; j < 8U; ++j) {
        cand.p1[j] = 0.92F;
        cand.p2[j] = 0.03F;
    }

    // solo_draft_count = 4 -> w = 5 rows -> padded tile = 8, free = 3 -> 3-row alternate branch at pivot_step = 2!
    const auto plan = opt.plan_solo_micro_tree(cand, 4U);
    check(plan.active && plan.main_rows == 5U && plan.padded_tile_rows == 8U && plan.free_rows == 3U,
          "micro-tree activates inside 8-row WMMA tile with 3 free rows");
    check(plan.pivot_step == 2U && plan.branch_rows == 3U && plan.total_rows == 8U,
          "micro-tree chooses highest-entropy eligible pivot and fills 3-row branch");
    check(plan.pivot_log_margin < 1.4 && plan.pivot_top2_mass > 0.65,
          "pivot satisfies log-margin < 1.4 and top2 mass > 0.65");
    // Verify DeviceEpochPacket::parent_row topology:
    // Main chain: 0 (root), 1->0, 2->1, 3->2, 4->3
    // Alt branch at pivot_step=2: row 5 -> parent 2, row 6 -> parent 5, row 7 -> parent 6.
    check(plan.parent_row[0] == kVerifyOptNoParent && plan.parent_row[1] == 0U && plan.parent_row[2] == 1U &&
              plan.parent_row[3] == 2U && plan.parent_row[4] == 3U &&
              plan.parent_row[5] == 2U && plan.parent_row[6] == 5U && plan.parent_row[7] == 6U,
          "micro-tree parent_row topology forks cleanly at pivot_step");

    // Only 1 free row (w = 7 -> padded 8, free = 1 < 2): inactive.
    const auto tight = opt.plan_solo_micro_tree(cand, 6U);
    check(!tight.active && tight.free_rows == 1U && tight.branch_rows == 0U && tight.total_rows == 7U,
          "micro-tree stays inactive when fewer than 2 free tile rows remain");

    // Tile boundary full (w = 8 -> padded 8, free = 0): inactive.
    const auto full = opt.plan_solo_micro_tree(cand, 7U);
    check(!full.active && full.free_rows == 0U && full.total_rows == 8U,
          "micro-tree stays inactive on full tile");

    // Second tile (w = 13 -> padded 16, free = 3): active!
    LaneDraftCandidates long_cand = cand;
    long_cand.count = 15U;
    for (std::uint32_t j = 8U; j < 15U; ++j) {
        long_cand.p1[j] = 0.90F;
        long_cand.p2[j] = 0.04F;
    }
    const auto tile16 = opt.plan_solo_micro_tree(long_cand, 12U);
    check(tile16.active && tile16.padded_tile_rows == 16U && tile16.free_rows == 3U &&
              tile16.branch_rows == 3U && tile16.total_rows == 16U && tile16.pivot_step == 2U &&
              tile16.parent_row[13] == 2U && tile16.parent_row[14] == 13U && tile16.parent_row[15] == 14U,
          "micro-tree activates inside 16-row WMMA tile");

    // Ineligible confidences (all high margin or low top-2 mass): inactive even with free rows.
    LaneDraftCandidates no_pivot;
    no_pivot.count = 4U;
    no_pivot.p1 = {0.95F, 0.92F, 0.30F, 0.25F};
    no_pivot.p2 = {0.02F, 0.03F, 0.25F, 0.20F};  // steps 0,1: margin >= 1.4; steps 2,3: mass <= 0.65
    const auto none = opt.plan_solo_micro_tree(no_pivot, 4U);
    check(!none.active && none.free_rows == 3U && none.branch_rows == 0U,
          "micro-tree stays inactive when no pivot meets entropy/mass criteria");
}

void test_asymmetric_3_gear_burst_hysteresis() {
    using namespace strix::spec;

    AsymmetricBurstController ctrl;
    check(ctrl.gear() == BurstGear::b8 && ctrl.block_size() == 8U && ctrl.max_drafts() == 7U,
          "burst controller starts in default B=8 gear");

    // r_prev = 5 stays in B8; r_prev = 6 promotes B8 -> B16.
    check(ctrl.observe_round(5U) == BurstGear::b8, "r_prev=5 stays in B8");
    check(ctrl.observe_round(6U) == BurstGear::b16, "r_prev=6 promotes B8 -> B16");
    check(ctrl.block_size() == 16U && ctrl.max_drafts() == 15U, "B16 exposes 15 max drafts");

    // Asymmetric hold in B16: r_prev = 7 HOLDS B16 (fixes symmetric 8/8 bug!); r_prev = 6 demotes to B8.
    check(ctrl.observe_round(7U) == BurstGear::b16, "r_prev=7 holds B16 (asymmetric hysteresis)");
    check(ctrl.observe_round(11U) == BurstGear::b16, "r_prev=11 holds B16");
    check(ctrl.observe_round(7U) == BurstGear::b16, "repeated r_prev=7 still holds B16");
    check(ctrl.observe_round(6U) == BurstGear::b8, "r_prev=6 demotes B16 -> B8");

    // Entropy spike drives EMA(acc) < 1.8 -> drops to B4.
    ctrl.reset();
    for (int i = 0; i < 6; ++i) (void)ctrl.observe_round(1U);
    check(ctrl.ema_accepted() < 1.8 && ctrl.gear() == BurstGear::b4 && ctrl.block_size() == 4U,
          "sustained entropy spike EMA(acc) < 1.8 enters B4 gear");

    // In B4: r_prev = 2 stays in B4; r_prev = 3 recovers to B8 without immediate ping-pong.
    check(ctrl.observe_round(2U) == BurstGear::b4, "r_prev=2 stays in B4");
    check(ctrl.observe_round(3U) == BurstGear::b8, "r_prev=3 recovers B4 -> B8");
    check(ctrl.observe_round(3U) == BurstGear::b8, "steady r_prev=3 stays in B8 without oscillation");

    // Fresh sustained entropy spike (two consecutive r_prev=1 rounds) drops EMA < 1.8 and re-enters B4 cleanly.
    (void)ctrl.observe_round(1U);
    check(ctrl.observe_round(1U) == BurstGear::b4 && ctrl.ema_accepted() < 1.8,
          "new r_prev=1 entropy spike re-enters B4");
}

void test_legacy_schedule_export() {
    using namespace strix::spec;
    VerifyWidthOptimizer opt;
    const auto sched = opt.export_legacy_schedule(4U);
    check(sched.kind == MtpDraftSchedule::Kind::survival && sched.count == MtpDraftSchedule::max_depth &&
              sched.horizon == MtpDraftSchedule::max_depth && sched.serial > 0.0,
          "legacy 7-slot MtpDraftSchedule export populates survival schedule");
}

}  // namespace

int main() {
    test_survival_matches_legacy_mtp_schedule();
    test_online_ema_piecewise_cost_model();
    test_solo_15_slot_dinkelbach();
    test_joint_cohort_dinkelbach();
    test_solo_micro_tree_trigger();
    test_asymmetric_3_gear_burst_hysteresis();
    test_legacy_schedule_export();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("verify width optimizer: PASS");
    return EXIT_SUCCESS;
}

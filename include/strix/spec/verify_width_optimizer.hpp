#pragma once
// Backend-neutral 15-slot speculative verify-width optimizer (VerifyWidthOptimizer),
// generalizing strix::spec::MtpDraftSchedule (mtp_draft_cut.hpp) from max_depth=7 to max_depth=15.
//
// Components (EXACT — proposal/scheduling policy only; target verifier decides every emitted token):
//   1. OnlineStepCostModel: Online EMA piecewise step-cost calibration T_verify(M_bucket, ctx_blocks)
//      with configurable load-time priors (zero compiled-in lab timings) and hardware-event EMA updates.
//   2. LogisticSurvivalModel: Top-1 + top-1/top-2 log-margin logistic survival predictor generalized
//      to 15 draft slots (matching MtpDraftSchedule::survival for steps 0..2 by default).
//   3. AsymmetricBurstController: 3-gear burst hysteresis B in {4, 8, 16}:
//        - B=8 -> B=16 promote at r_prev >= 6 (>= 5/7 drafts accepted)
//        - B=16 hold while r_prev >= 7 (>= 6/15 drafts accepted)
//        - B=4 entered on entropy spike EMA(acc) < 1.8
//        - B=4 -> B=8 recover at r_prev >= 3 (>= 2/3 drafts accepted)
//   4. VerifyWidthOptimizer:
//        - Solo-span 15-slot Logistic Dinkelbach (max_depth = 15, M in 1..16)
//        - Joint Multi-Span Cohort Dinkelbach (C = 1..8 rag-packed variable d_i maximizing
//          (C + sum_{i,j} S_{i,j}) / T_round(M*, ctx_blocks), globally optimal by monotonic survival)
//        - Solo C=1 free-tile 2-branch micro-tree trigger filling >= 2 unused WMMA tile rows
//          with a 2-3 token alternate branch at the highest-entropy eligible pivot
//          (log(p_1 / p_2) < 1.4, p_1 + p_2 > 0.65).

#include "strix/spec/mtp/mtp_draft_cut.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::spec {

inline constexpr std::uint32_t kVerifyOptMaxDepth = 15U;
inline constexpr std::uint32_t kVerifyOptMaxBlock = kVerifyOptMaxDepth + 1U;  // 16 rows (1 anchor + 15 drafts)
inline constexpr std::uint32_t kVerifyOptMaxCohortLanes = 8U;
inline constexpr std::uint32_t kVerifyOptMaxTotalRows = 64U;
inline constexpr std::uint32_t kVerifyOptNoParent = std::numeric_limits<std::uint32_t>::max();

// Logistic survival predictor using top-1 probability, top-1/top-2 log-margin, and step decay.
// Default coefficients preserve MtpDraftSchedule::survival (mtp_draft_cut.hpp) for steps 0..2.
struct LogisticSurvivalModel {
    double bias = 0.1956;
    double logit_weight = 1.0131;
    double margin_weight = -0.4434;
    double step1_penalty = -0.3505;
    double step2_penalty = -0.7112;
    double tail_step_slope = 0.0;  // additional per-step log-odds decay for step >= 3

    [[nodiscard]] static double clamp(double value, double lo, double hi) noexcept {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    [[nodiscard]] static double logit(double probability) noexcept {
        const double p = clamp(probability, 1e-6, 1.0 - 1e-6);
        return std::log(p / (1.0 - p));
    }

    [[nodiscard]] static double sigmoid(double value) noexcept {
        return 1.0 / (1.0 + std::exp(-clamp(value, -30.0, 30.0)));
    }

    // Natural log-margin log(p1 / p2), clamped to [0, 12] when p1 >= p2.
    [[nodiscard]] static double log_margin(float p1, float p2) noexcept {
        const double r = clamp(static_cast<double>(p1), 1e-6, 1.0) / clamp(static_cast<double>(p2), 1e-6, 1.0);
        const double m = std::log(r);
        return m < 12.0 ? m : 12.0;
    }

    [[nodiscard]] double step_survival(std::uint32_t step, float p1, float p2) const noexcept {
        double z = bias;
        z += logit_weight * logit(static_cast<double>(p1));
        z += margin_weight * log_margin(p1, p2);
        if (step == 1U) {
            z += step1_penalty;
        } else if (step >= 2U) {
            z += step2_penalty - tail_step_slope * static_cast<double>(step - 2U);
        }
        return sigmoid(z);
    }
};

// Online EMA piecewise step-cost calibrator for T_verify(M_bucket, ctx_blocks).
// Width buckets M_bucket capture discrete verify-graph widths (e.g. 1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64),
// and each width bucket maintains a piecewise-linear cost curve across context-block anchors.
// No laboratory timings are compiled in: callers supply load-time calibration or seed from first observations.
class OnlineStepCostModel {
public:
    static constexpr std::size_t kMaxWidthBuckets = 12U;
    static constexpr std::size_t kMaxCtxAnchors = 6U;

    struct Config {
        double ema_alpha = 0.05;
        std::size_t width_bucket_count = 11U;
        std::array<std::uint32_t, kMaxWidthBuckets> width_buckets{
            1U, 2U, 4U, 8U, 12U, 16U, 20U, 24U, 32U, 48U, 64U, 0U};
        std::size_t ctx_anchor_count = 5U;
        // Context anchors in caller-defined blocks (e.g., 1K-token blocks: 0, 4, 16, 64, 256).
        std::array<std::uint32_t, kMaxCtxAnchors> ctx_anchors{0U, 4U, 16U, 64U, 256U, 0U};
        double prior_base_ms = 1.0;             // neutral unit-scale prior until calibrated
        double prior_per_row_ms = 0.05;         // neutral per-row prior slope
        double prior_per_ctx_block_ms = 0.005;  // neutral per-context-block prior slope
        double prior_draft_ms = 0.15;           // neutral drafter prior
        double prior_overhead_ms = 0.0;         // fixed non-verify round overhead prior
    };

    OnlineStepCostModel() : OnlineStepCostModel(Config{}) {}

    explicit OnlineStepCostModel(const Config& cfg) : cfg_(cfg) {
        if (!(cfg_.ema_alpha > 0.0 && cfg_.ema_alpha <= 1.0) || cfg_.width_bucket_count == 0U ||
            cfg_.width_bucket_count > kMaxWidthBuckets || cfg_.ctx_anchor_count == 0U ||
            cfg_.ctx_anchor_count > kMaxCtxAnchors || !(cfg_.prior_base_ms > 0.0) ||
            cfg_.prior_per_row_ms < 0.0 || cfg_.prior_per_ctx_block_ms < 0.0 ||
            cfg_.prior_draft_ms < 0.0 || cfg_.prior_overhead_ms < 0.0) {
            throw std::invalid_argument("verify width optimizer: invalid OnlineStepCostModel config");
        }
        for (std::size_t i = 0; i < cfg_.width_bucket_count; ++i) {
            if (cfg_.width_buckets[i] == 0U ||
                (i > 0U && cfg_.width_buckets[i] <= cfg_.width_buckets[i - 1U])) {
                throw std::invalid_argument("verify width optimizer: width_buckets must be strictly ascending > 0");
            }
        }
        for (std::size_t c = 0; c < cfg_.ctx_anchor_count; ++c) {
            if (c > 0U && cfg_.ctx_anchors[c] <= cfg_.ctx_anchors[c - 1U]) {
                throw std::invalid_argument("verify width optimizer: ctx_anchors must be strictly ascending");
            }
        }
        reset_to_priors();
    }

    void reset_to_priors() noexcept {
        draft_ema_ms_ = cfg_.prior_draft_ms;
        draft_samples_ = 0ULL;
        overhead_ema_ms_ = cfg_.prior_overhead_ms;
        overhead_samples_ = 0ULL;
        for (std::size_t wi = 0; wi < cfg_.width_bucket_count; ++wi) {
            const auto rows = static_cast<double>(cfg_.width_buckets[wi]);
            for (std::size_t ci = 0; ci < cfg_.ctx_anchor_count; ++ci) {
                const auto ctx = static_cast<double>(cfg_.ctx_anchors[ci]);
                verify_ema_ms_[wi][ci] =
                    cfg_.prior_base_ms + cfg_.prior_per_row_ms * (rows - 1.0) + cfg_.prior_per_ctx_block_ms * ctx;
                verify_samples_[wi][ci] = 0ULL;
            }
        }
    }

    // Set an explicit load-time calibrated verify table entry without marking it as stale prior.
    void seed_verify_ms(std::uint32_t width_rows, std::uint32_t ctx_blocks, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms))
            throw std::invalid_argument("verify width optimizer: seeded verify ms must be positive and finite");
        const std::size_t wi = bucket_index(width_rows);
        const std::size_t ci = nearest_ctx_anchor(ctx_blocks);
        verify_ema_ms_[wi][ci] = ms;
        verify_samples_[wi][ci] = 1ULL;
    }

    // Online EMA update from a measured verify hardware event timing.
    // Updates the enclosing context anchors proportionally to interpolation weights so piecewise queries stay smooth.
    void observe_verify_ms(std::uint32_t width_rows, std::uint32_t ctx_blocks, double observed_ms) noexcept {
        if (width_rows == 0U || !(observed_ms > 0.0) || !std::isfinite(observed_ms)) return;
        const std::size_t wi = bucket_index(width_rows);
        const auto [lo, hi, frac] = ctx_bracket(ctx_blocks);
        if (lo == hi || frac <= 0.0) {
            update_cell(wi, lo, observed_ms, cfg_.ema_alpha);
            return;
        }
        if (frac >= 1.0) {
            update_cell(wi, hi, observed_ms, cfg_.ema_alpha);
            return;
        }
        // Weighted EMA update across the two bracketing context anchors.
        update_cell(wi, lo, observed_ms, cfg_.ema_alpha * (1.0 - frac));
        update_cell(wi, hi, observed_ms, cfg_.ema_alpha * frac);
    }

    void observe_draft_ms(double observed_ms) noexcept {
        if (!(observed_ms >= 0.0) || !std::isfinite(observed_ms)) return;
        if (draft_samples_ == 0ULL) {
            draft_ema_ms_ = observed_ms;
        } else {
            draft_ema_ms_ = (1.0 - cfg_.ema_alpha) * draft_ema_ms_ + cfg_.ema_alpha * observed_ms;
        }
        ++draft_samples_;
    }

    void observe_overhead_ms(double observed_ms) noexcept {
        if (!(observed_ms >= 0.0) || !std::isfinite(observed_ms)) return;
        if (overhead_samples_ == 0ULL) {
            overhead_ema_ms_ = observed_ms;
        } else {
            overhead_ema_ms_ = (1.0 - cfg_.ema_alpha) * overhead_ema_ms_ + cfg_.ema_alpha * observed_ms;
        }
        ++overhead_samples_;
    }

    // Smallest admitted width bucket >= rows (clamped to the largest configured bucket).
    [[nodiscard]] std::uint32_t bucket_for_rows(std::uint32_t rows) const noexcept {
        return cfg_.width_buckets[bucket_index(rows)];
    }

    // Piecewise-linear prediction of T_verify(M_bucket(rows), ctx_blocks).
    [[nodiscard]] double predict_verify_ms(std::uint32_t rows, std::uint32_t ctx_blocks) const noexcept {
        const std::size_t wi = bucket_index(rows);
        if (cfg_.ctx_anchor_count == 1U) return verify_ema_ms_[wi][0];
        if (ctx_blocks <= cfg_.ctx_anchors[0]) return verify_ema_ms_[wi][0];
        const std::size_t last = cfg_.ctx_anchor_count - 1U;
        if (ctx_blocks >= cfg_.ctx_anchors[last]) {
            // Linear extrapolation beyond the top anchor using the top segment slope (clamped >= 0).
            const double x0 = static_cast<double>(cfg_.ctx_anchors[last - 1U]);
            const double x1 = static_cast<double>(cfg_.ctx_anchors[last]);
            const double y0 = verify_ema_ms_[wi][last - 1U];
            const double y1 = verify_ema_ms_[wi][last];
            const double slope = std::max(0.0, (y1 - y0) / (x1 - x0));
            return y1 + slope * (static_cast<double>(ctx_blocks) - x1);
        }
        const auto [lo, hi, frac] = ctx_bracket(ctx_blocks);
        return verify_ema_ms_[wi][lo] * (1.0 - frac) + verify_ema_ms_[wi][hi] * frac;
    }

    [[nodiscard]] double predict_round_ms(std::uint32_t verify_rows, std::uint32_t ctx_blocks,
                                          double extra_draft_ms = -1.0) const noexcept {
        const double draft_ms = extra_draft_ms >= 0.0 ? extra_draft_ms : draft_ema_ms_;
        return predict_verify_ms(verify_rows, ctx_blocks) + draft_ms + overhead_ema_ms_;
    }

    [[nodiscard]] double draft_ema_ms() const noexcept { return draft_ema_ms_; }
    [[nodiscard]] double overhead_ema_ms() const noexcept { return overhead_ema_ms_; }
    [[nodiscard]] std::uint64_t verify_samples(std::uint32_t width_rows, std::uint32_t ctx_blocks) const noexcept {
        return verify_samples_[bucket_index(width_rows)][nearest_ctx_anchor(ctx_blocks)];
    }
    [[nodiscard]] const Config& config() const noexcept { return cfg_; }

private:
    struct Bracket {
        std::size_t lo;
        std::size_t hi;
        double frac;
    };

    [[nodiscard]] std::size_t bucket_index(std::uint32_t rows) const noexcept {
        for (std::size_t i = 0; i < cfg_.width_bucket_count; ++i) {
            if (rows <= cfg_.width_buckets[i]) return i;
        }
        return cfg_.width_bucket_count - 1U;
    }

    [[nodiscard]] std::size_t nearest_ctx_anchor(std::uint32_t ctx_blocks) const noexcept {
        std::size_t best = 0U;
        std::uint64_t best_dist = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < cfg_.ctx_anchor_count; ++i) {
            const auto a = cfg_.ctx_anchors[i];
            const std::uint64_t d = ctx_blocks >= a ? (ctx_blocks - a) : (a - ctx_blocks);
            if (d < best_dist) {
                best_dist = d;
                best = i;
            }
        }
        return best;
    }

    [[nodiscard]] Bracket ctx_bracket(std::uint32_t ctx_blocks) const noexcept {
        if (cfg_.ctx_anchor_count == 1U || ctx_blocks <= cfg_.ctx_anchors[0]) return {0U, 0U, 0.0};
        const std::size_t last = cfg_.ctx_anchor_count - 1U;
        if (ctx_blocks >= cfg_.ctx_anchors[last]) return {last, last, 1.0};
        for (std::size_t i = 0; i < last; ++i) {
            const auto a0 = cfg_.ctx_anchors[i];
            const auto a1 = cfg_.ctx_anchors[i + 1U];
            if (ctx_blocks >= a0 && ctx_blocks <= a1) {
                const double frac = static_cast<double>(ctx_blocks - a0) / static_cast<double>(a1 - a0);
                return {i, i + 1U, frac};
            }
        }
        return {last, last, 1.0};
    }

    void update_cell(std::size_t wi, std::size_t ci, double observed_ms, double alpha) noexcept {
        if (verify_samples_[wi][ci] == 0ULL) {
            verify_ema_ms_[wi][ci] = observed_ms;
        } else {
            verify_ema_ms_[wi][ci] = (1.0 - alpha) * verify_ema_ms_[wi][ci] + alpha * observed_ms;
        }
        ++verify_samples_[wi][ci];
    }

    Config cfg_{};
    std::array<std::array<double, kMaxCtxAnchors>, kMaxWidthBuckets> verify_ema_ms_{};
    std::array<std::array<std::uint64_t, kMaxCtxAnchors>, kMaxWidthBuckets> verify_samples_{};
    double draft_ema_ms_ = 0.0;
    std::uint64_t draft_samples_ = 0ULL;
    double overhead_ema_ms_ = 0.0;
    std::uint64_t overhead_samples_ = 0ULL;
};

// True asymmetric 3-gear burst hysteresis controller for block sizes B in {4, 8, 16}.
// Eliminates symmetric 8/8 threshold thrashing:
//   - B=8 -> B=16 promotes at r_prev >= 6 (>= 5/7 drafts accepted)
//   - B=16 holds while r_prev >= 7 (>= 6/15 drafts accepted)
//   - B=4 entered on entropy spike EMA(acc) < 1.8
//   - B=4 -> B=8 recovers at r_prev >= 3 (>= 2/3 drafts accepted)
enum class BurstGear : std::uint32_t {
    b4 = 4U,
    b8 = 8U,
    b16 = 16U,
};

struct BurstHysteresisConfig {
    std::uint32_t b8_to_b16_promote = 6U;  // r_prev >= 6 promotes B8 -> B16
    std::uint32_t b16_hold_min = 7U;       // r_prev >= 7 holds B16 (demotes to B8 at <= 6)
    double b4_enter_ema = 1.8;             // EMA(acc) < 1.8 triggers B4 entropy-spike gear
    std::uint32_t b4_recover_min = 3U;     // r_prev >= 3 recovers B4 -> B8
    double ema_alpha = 0.30;               // smoothing factor for EMA(acc)
    double initial_ema = 3.0;              // neutral warm start before first round
};

class AsymmetricBurstController {
public:
    explicit AsymmetricBurstController(BurstHysteresisConfig cfg = {})
        : cfg_(cfg), gear_(BurstGear::b8), ema_accepted_(cfg.initial_ema) {
        if (!(cfg_.ema_alpha > 0.0 && cfg_.ema_alpha <= 1.0) || cfg_.b8_to_b16_promote == 0U ||
            cfg_.b16_hold_min == 0U || cfg_.b4_recover_min == 0U || !(cfg_.b4_enter_ema > 0.0)) {
            throw std::invalid_argument("verify width optimizer: invalid BurstHysteresisConfig");
        }
    }

    // Update controller with accepted token count r_prev (anchor + accepted drafts, >= 1) from the completed round.
    BurstGear observe_round(std::uint32_t r_prev) noexcept {
        const auto acc = static_cast<double>(r_prev);
        ema_accepted_ = (1.0 - cfg_.ema_alpha) * ema_accepted_ + cfg_.ema_alpha * acc;
        ++rounds_;

        switch (gear_) {
        case BurstGear::b4:
            if (r_prev >= cfg_.b4_recover_min) {
                gear_ = BurstGear::b8;
                // Lift EMA floor on explicit recovery to prevent immediate single-step oscillation back to B4.
                if (ema_accepted_ < cfg_.b4_enter_ema) ema_accepted_ = cfg_.b4_enter_ema;
            }
            break;
        case BurstGear::b8:
            if (ema_accepted_ < cfg_.b4_enter_ema && r_prev < cfg_.b4_recover_min) {
                gear_ = BurstGear::b4;
            } else if (r_prev >= cfg_.b8_to_b16_promote) {
                gear_ = BurstGear::b16;
            }
            break;
        case BurstGear::b16:
            if (ema_accepted_ < cfg_.b4_enter_ema && r_prev < cfg_.b4_recover_min) {
                gear_ = BurstGear::b4;
            } else if (r_prev < cfg_.b16_hold_min) {
                gear_ = BurstGear::b8;
            }
            break;
        }
        return gear_;
    }

    void reset(BurstGear initial = BurstGear::b8) noexcept {
        gear_ = initial;
        ema_accepted_ = cfg_.initial_ema;
        rounds_ = 0ULL;
    }

    [[nodiscard]] BurstGear gear() const noexcept { return gear_; }
    [[nodiscard]] std::uint32_t block_size() const noexcept { return static_cast<std::uint32_t>(gear_); }
    [[nodiscard]] std::uint32_t max_drafts() const noexcept { return block_size() - 1U; }
    [[nodiscard]] double ema_accepted() const noexcept { return ema_accepted_; }
    [[nodiscard]] std::uint64_t rounds() const noexcept { return rounds_; }
    [[nodiscard]] const BurstHysteresisConfig& config() const noexcept { return cfg_; }

private:
    BurstHysteresisConfig cfg_{};
    BurstGear gear_ = BurstGear::b8;
    double ema_accepted_ = 3.0;
    std::uint64_t rounds_ = 0ULL;
};

// Candidate draft probabilities for one lane (up to 15 draft positions).
struct LaneDraftCandidates {
    std::uint32_t count = 0U;  // number of candidate draft positions in 0..15
    std::array<float, kVerifyOptMaxDepth> p1{};
    std::array<float, kVerifyOptMaxDepth> p2{};
    std::uint32_t max_admitted = kVerifyOptMaxDepth;  // per-lane cap (e.g. <= 5 at C=8, <= 15 at C=1..4)
};

// Result of solo-span 15-slot Logistic Dinkelbach width optimization.
struct SoloWidthDecision {
    std::uint32_t draft_count = 0U;      // optimal drafts d* in 0..15
    std::uint32_t verify_rows = 1U;      // 1 + d* in 1..16
    double expected_tokens = 1.0;        // 1 + sum_{j<d*} S_j
    double predicted_round_ms = 0.0;     // T_round(1 + d*, ctx_blocks)
    double tokens_per_ms = 0.0;          // optimal Dinkelbach ratio rho*
    std::uint32_t dinkelbach_iters = 0U; // iterations to exact fractional fixed point
    std::array<double, kVerifyOptMaxDepth> step_survival{};
    std::array<double, kVerifyOptMaxDepth> cumulative_survival{};
};

// Result of Joint Multi-Span Cohort Dinkelbach optimization across C = 1..8 lanes.
struct CohortWidthDecision {
    std::uint32_t lanes = 0U;            // C in 1..8
    std::uint32_t total_verify_rows = 0U; // M* = C + sum_i d_i
    std::uint32_t total_drafts = 0U;      // sum_i d_i
    double expected_tokens = 0.0;         // C + sum_{i, j<d_i} S_{i,j}
    double predicted_round_ms = 0.0;      // T_round(M*, ctx_blocks)
    double tokens_per_ms = 0.0;           // optimal aggregate rate rho*
    std::uint32_t dinkelbach_iters = 0U;
    std::array<std::uint32_t, kVerifyOptMaxCohortLanes> lane_drafts{};  // variable rag-packed d_i
};

// Configuration & result for solo C=1 free-tile 2-branch micro-tree verification.
struct MicroTreeConfig {
    std::uint32_t tile_rows = 8U;         // WMMA hardware tile quantum (8 or 16 rows)
    std::uint32_t max_total_rows = 16U;   // maximum solo verify tile width
    std::uint32_t min_free_rows = 2U;     // require >= 2 free tile rows to branch
    std::uint32_t max_branch_rows = 3U;   // 2-3 token alternate branch
    double max_log_margin = 1.4;          // trigger when log(p1 / p2) < 1.4
    double min_top2_mass = 0.65;          // trigger when p1 + p2 > 0.65
};

struct MicroTreePlan {
    bool active = false;
    std::uint32_t main_rows = 1U;         // w = 1 + draft_count
    std::uint32_t padded_tile_rows = 8U;  // hardware tile boundary enclosing w
    std::uint32_t free_rows = 0U;         // padded_tile_rows - main_rows
    std::uint32_t pivot_step = 0U;        // draft step j in 0..(draft_count-1) where branch forks
    std::uint32_t branch_rows = 0U;       // 0 if inactive, else 2..3 (<= free_rows)
    std::uint32_t total_rows = 1U;        // main_rows + branch_rows (<= padded_tile_rows)
    double pivot_log_margin = 0.0;
    double pivot_top2_mass = 0.0;
    // DeviceEpochPacket::parent_row topology for rows 0..total_rows-1 (root row 0 has kVerifyOptNoParent).
    std::array<std::uint32_t, kVerifyOptMaxBlock> parent_row{};
};

// Unified backend-neutral 15-slot verify-width optimizer.
class VerifyWidthOptimizer {
public:
    explicit VerifyWidthOptimizer(OnlineStepCostModel cost_model = OnlineStepCostModel{},
                                  LogisticSurvivalModel survival = LogisticSurvivalModel{},
                                  MicroTreeConfig micro_tree = MicroTreeConfig{})
        : cost_(std::move(cost_model)), survival_(survival), micro_tree_(micro_tree) {
        if (micro_tree_.tile_rows == 0U || micro_tree_.max_total_rows == 0U ||
            micro_tree_.max_total_rows > kVerifyOptMaxBlock || micro_tree_.min_free_rows == 0U ||
            micro_tree_.max_branch_rows < micro_tree_.min_free_rows) {
            throw std::invalid_argument("verify width optimizer: invalid MicroTreeConfig");
        }
    }

    // 1. Solo-span 15-slot Logistic Dinkelbach optimizer (C=1, up to 15 drafts -> M in 1..16).
    [[nodiscard]] SoloWidthDecision optimize_solo(const LaneDraftCandidates& cand, std::uint32_t ctx_blocks,
                                                  double extra_draft_ms = -1.0) const {
        const std::uint32_t limit = std::min({cand.count, cand.max_admitted, kVerifyOptMaxDepth});
        SoloWidthDecision out;

        std::array<double, kVerifyOptMaxBlock> expected{};
        std::array<double, kVerifyOptMaxBlock> round_ms{};
        expected[0] = 1.0;
        round_ms[0] = cost_.predict_round_ms(1U, ctx_blocks, extra_draft_ms);

        double cum = 1.0;
        for (std::uint32_t j = 0; j < limit; ++j) {
            const double p_s = survival_.step_survival(j, cand.p1[j], cand.p2[j]);
            cum *= p_s;
            out.step_survival[j] = p_s;
            out.cumulative_survival[j] = cum;
            expected[j + 1U] = expected[j] + cum;
            round_ms[j + 1U] = cost_.predict_round_ms(j + 2U, ctx_blocks, extra_draft_ms);
        }

        // Exact Dinkelbach fractional iteration: rho_{t+1} = E(d_t) / T(d_t), solving max_d (E(d) - rho * T(d)).
        double rho = expected[0] / round_ms[0];
        std::uint32_t best_d = 0U;
        std::uint32_t iters = 0U;
        constexpr std::uint32_t kMaxDinkelbachIters = 16U;
        for (; iters < kMaxDinkelbachIters; ++iters) {
            std::uint32_t argmax_d = 0U;
            double best_gap = expected[0] - rho * round_ms[0];
            for (std::uint32_t d = 1U; d <= limit; ++d) {
                const double gap = expected[d] - rho * round_ms[d];
                if (gap > best_gap + 1e-12) {
                    best_gap = gap;
                    argmax_d = d;
                }
            }
            const double next_rho = expected[argmax_d] / round_ms[argmax_d];
            best_d = argmax_d;
            if (best_gap <= 1e-12 || std::abs(next_rho - rho) <= 1e-12) {
                rho = next_rho;
                ++iters;
                break;
            }
            rho = next_rho;
        }

        out.draft_count = best_d;
        out.verify_rows = 1U + best_d;
        out.expected_tokens = expected[best_d];
        out.predicted_round_ms = round_ms[best_d];
        out.tokens_per_ms = rho;
        out.dinkelbach_iters = iters;
        return out;
    }

    // 2. Joint Multi-Span Cohort Dinkelbach optimizer (C = 1..8 rag-packed variable d_i).
    // Ranks all candidate slots (lane i, depth j) across all C lanes by marginal expected survival
    // S_{i,j} = prod_{k<=j} p_i(k) and finds the globally optimal rag-packed allocation maximizing
    // (C + sum_{i,j<d_i} S_{i,j}) / T_round(M*, ctx_blocks), subject to M* <= max_total_rows.
    // Optional allowed_total_rows restricts M* to specific discrete hardware widths (e.g. {16, 24});
    // empty span allows any M* in [C .. max_total_rows].
    [[nodiscard]] CohortWidthDecision optimize_cohort(
        std::span<const LaneDraftCandidates> lanes, std::uint32_t ctx_blocks,
        std::uint32_t max_total_rows = kVerifyOptMaxTotalRows,
        std::span<const std::uint32_t> allowed_total_rows = {},
        double extra_draft_ms = -1.0) const {
        if (lanes.empty() || lanes.size() > kVerifyOptMaxCohortLanes)
            throw std::invalid_argument("verify width optimizer: cohort lane count must be in 1..8");
        const auto c_lanes = static_cast<std::uint32_t>(lanes.size());
        if (max_total_rows < c_lanes || max_total_rows > kVerifyOptMaxTotalRows)
            throw std::invalid_argument("verify width optimizer: invalid max_total_rows for cohort");

        struct MarginalSlot {
            double survival;
            std::uint8_t lane;
            std::uint8_t depth;
        };
        std::array<MarginalSlot, kVerifyOptMaxCohortLanes * kVerifyOptMaxDepth> pool{};
        std::size_t pool_size = 0U;

        for (std::uint32_t i = 0; i < c_lanes; ++i) {
            const auto& lc = lanes[i];
            const std::uint32_t limit = std::min({lc.count, lc.max_admitted, kVerifyOptMaxDepth});
            double cum = 1.0;
            for (std::uint32_t j = 0; j < limit; ++j) {
                cum *= survival_.step_survival(j, lc.p1[j], lc.p2[j]);
                pool[pool_size++] = {cum, static_cast<std::uint8_t>(i), static_cast<std::uint8_t>(j)};
            }
        }

        // Sort descending by marginal survival S_{i,j}.
        // Deterministic tie-breaking on (depth asc, lane asc) strictly preserves prefix feasibility
        // because S_{i,0} >= S_{i,1} >= ... for every lane i.
        std::sort(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(pool_size),
                  [](const MarginalSlot& a, const MarginalSlot& b) {
                      if (a.survival != b.survival) return a.survival > b.survival;
                      if (a.depth != b.depth) return a.depth < b.depth;
                      return a.lane < b.lane;
                  });

        const std::uint32_t max_drafts =
            std::min(static_cast<std::uint32_t>(pool_size), max_total_rows - c_lanes);

        // Prefix sums of expected tokens for D = 0..max_drafts.
        std::array<double, kVerifyOptMaxTotalRows + 1U> expected{};
        std::array<double, kVerifyOptMaxTotalRows + 1U> round_ms{};
        expected[0] = static_cast<double>(c_lanes);
        round_ms[0] = cost_.predict_round_ms(c_lanes, ctx_blocks, extra_draft_ms);
        for (std::uint32_t d = 1U; d <= max_drafts; ++d) {
            expected[d] = expected[d - 1U] + pool[d - 1U].survival;
            round_ms[d] = cost_.predict_round_ms(c_lanes + d, ctx_blocks, extra_draft_ms);
        }

        // Collect feasible draft totals D in [0..max_drafts].
        std::array<std::uint32_t, kVerifyOptMaxTotalRows + 1U> candidates{};
        std::size_t cand_count = 0U;
        if (allowed_total_rows.empty()) {
            for (std::uint32_t d = 0U; d <= max_drafts; ++d) candidates[cand_count++] = d;
        } else {
            for (const std::uint32_t m_target : allowed_total_rows) {
                if (m_target < c_lanes || m_target > max_total_rows) continue;
                const std::uint32_t d = std::min(m_target - c_lanes, max_drafts);
                bool dup = false;
                for (std::size_t k = 0; k < cand_count; ++k) {
                    if (candidates[k] == d) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) candidates[cand_count++] = d;
            }
            if (cand_count == 0U) candidates[cand_count++] = 0U;
        }

        // Exact Dinkelbach fractional iteration over feasible total draft counts D.
        std::uint32_t best_d = candidates[0];
        double rho = expected[best_d] / round_ms[best_d];
        std::uint32_t iters = 0U;
        constexpr std::uint32_t kMaxDinkelbachIters = 16U;
        for (; iters < kMaxDinkelbachIters; ++iters) {
            std::uint32_t argmax_d = candidates[0];
            double best_gap = expected[argmax_d] - rho * round_ms[argmax_d];
            for (std::size_t k = 1U; k < cand_count; ++k) {
                const std::uint32_t d = candidates[k];
                const double gap = expected[d] - rho * round_ms[d];
                if (gap > best_gap + 1e-12) {
                    best_gap = gap;
                    argmax_d = d;
                }
            }
            const double next_rho = expected[argmax_d] / round_ms[argmax_d];
            best_d = argmax_d;
            if (best_gap <= 1e-12 || std::abs(next_rho - rho) <= 1e-12) {
                rho = next_rho;
                ++iters;
                break;
            }
            rho = next_rho;
        }

        CohortWidthDecision out;
        out.lanes = c_lanes;
        out.total_drafts = best_d;
        out.total_verify_rows = c_lanes + best_d;
        out.expected_tokens = expected[best_d];
        out.predicted_round_ms = round_ms[best_d];
        out.tokens_per_ms = rho;
        out.dinkelbach_iters = iters;
        for (std::uint32_t r = 0U; r < best_d; ++r) {
            ++out.lane_drafts[pool[r].lane];
        }
        return out;
    }

    // 3. Solo C=1 free-tile 2-branch micro-tree trigger.
    // When solo width w leaves >= 2 unused rows inside the current WMMA hardware tile (8 or 16 rows),
    // allocates a 2-3 token alternate branch at the highest-entropy eligible pivot
    // (log(p1/p2) < 1.4 and p1 + p2 > 0.65) and populates DeviceEpochPacket::parent_row topology.
    [[nodiscard]] MicroTreePlan plan_solo_micro_tree(const LaneDraftCandidates& cand,
                                                     std::uint32_t solo_draft_count) const noexcept {
        const std::uint32_t clamped_drafts = std::min({solo_draft_count, cand.count, kVerifyOptMaxDepth});
        const std::uint32_t w = 1U + clamped_drafts;

        MicroTreePlan plan;
        plan.main_rows = w;
        const std::uint32_t tiles = (w + micro_tree_.tile_rows - 1U) / micro_tree_.tile_rows;
        plan.padded_tile_rows = std::min(tiles * micro_tree_.tile_rows, micro_tree_.max_total_rows);
        plan.free_rows = plan.padded_tile_rows > w ? plan.padded_tile_rows - w : 0U;
        plan.total_rows = w;
        plan.parent_row.fill(kVerifyOptNoParent);
        for (std::uint32_t r = 1U; r < w; ++r) {
            plan.parent_row[r] = r - 1U;
        }

        if (plan.free_rows < micro_tree_.min_free_rows || clamped_drafts == 0U) {
            return plan;
        }

        // Search for the highest-entropy (smallest top-1/top-2 log-margin) eligible pivot across draft steps.
        bool found = false;
        std::uint32_t best_pivot = 0U;
        double best_margin = std::numeric_limits<double>::infinity();
        double best_mass = 0.0;

        for (std::uint32_t j = 0U; j < clamped_drafts; ++j) {
            const float p1 = cand.p1[j];
            const float p2 = cand.p2[j];
            if (!(p1 > 0.0F) || !(p2 > 0.0F) || p2 > p1) continue;
            const double mass = static_cast<double>(p1) + static_cast<double>(p2);
            const double margin = LogisticSurvivalModel::log_margin(p1, p2);
            if (margin < micro_tree_.max_log_margin && mass > micro_tree_.min_top2_mass) {
                if (!found || margin < best_margin - 1e-12) {
                    found = true;
                    best_pivot = j;
                    best_margin = margin;
                    best_mass = mass;
                }
            }
        }

        if (!found) return plan;

        plan.active = true;
        plan.pivot_step = best_pivot;
        plan.branch_rows = std::min(plan.free_rows, micro_tree_.max_branch_rows);
        plan.total_rows = w + plan.branch_rows;
        plan.pivot_log_margin = best_margin;
        plan.pivot_top2_mass = best_mass;

        // First alternate-branch row forks from the row that predicted pivot_step (row == pivot_step).
        plan.parent_row[w] = best_pivot;
        for (std::uint32_t k = 1U; k < plan.branch_rows; ++k) {
            plan.parent_row[w + k] = w + k - 1U;
        }
        return plan;
    }

    // Export a 7-slot MtpDraftSchedule snapshot for compatibility with legacy device-cut consumers.
    [[nodiscard]] MtpDraftSchedule export_legacy_schedule(std::uint32_t ctx_blocks,
                                                          std::uint32_t horizon = MtpDraftSchedule::max_depth) const noexcept {
        MtpDraftSchedule s;
        s.kind = MtpDraftSchedule::Kind::survival;
        s.horizon = std::min(horizon, MtpDraftSchedule::max_depth);
        s.bias = survival_.bias;
        s.draft = cost_.draft_ema_ms();
        s.serial = cost_.predict_verify_ms(1U, ctx_blocks);
        std::uint32_t count = 0U;
        for (std::uint32_t rows = 2U; rows <= MtpDraftSchedule::max_depth + 1U && count < MtpDraftSchedule::max_depth; ++rows) {
            s.owners[count++] = {cost_.predict_verify_ms(rows, ctx_blocks), rows, false};
        }
        s.count = count;
        return s;
    }

    [[nodiscard]] OnlineStepCostModel& cost_model() noexcept { return cost_; }
    [[nodiscard]] const OnlineStepCostModel& cost_model() const noexcept { return cost_; }
    [[nodiscard]] const LogisticSurvivalModel& survival_model() const noexcept { return survival_; }
    [[nodiscard]] const MicroTreeConfig& micro_tree_config() const noexcept { return micro_tree_; }

private:
    OnlineStepCostModel cost_;
    LogisticSurvivalModel survival_;
    MicroTreeConfig micro_tree_;
};

}  // namespace strix::spec

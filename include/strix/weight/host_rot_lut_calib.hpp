#pragma once
// Calibrated packing into the rotated micro-tiered rows of strix/weight/formats/rot_lut_g32.hpp (rot-lut4-g32-v1 /
// rot-lut6-g32-v1), host only, any model. Everything here works in the rotated basis: the caller passes W' = W R^T
// (core::iu4r::rotate_rows on the weight rows) and the second moments of the rotated inputs H' = R H R^T
// (core::iu4r::rotate_moments), straight from the BF16 source weights; no intermediate quantised copy is read.
//
// Pieces, each usable alone:
//   fit_table                 the per-tensor level table: a generalised-Gaussian Lloyd-Max grid whose shape matches the
//                             kurtosis of the group-normalised weights, then least-squares level updates on the rows.
//   verified_inverse_factor   damped H', its upper factor U (H'^-1 = U^T U) and the checked identity
//                             max |U^T U H' - I| < 1e-5 (throws otherwise: a transposed or ill-conditioned factor never
//                             reaches the coder).
//   quantise                  per row: (A) error-fed coding in ascending K through U (LDLQ), the tier of a group chosen
//                             when the group is reached; (B) the closed-form H'-weighted refit of the row scale and of
//                             every group tier; (C) coordinate descent sweeps in descending input energy, each step
//                             accepted only when it lowers the output error. (B) and (C) alternate cd_sweeps times and
//                             the output error never rises from one stage to the next (RowTrace records it).
//   RoutedConeMoments         per-expert moments of a routed bank, weighted by the squared gate, shrunk towards the
//                             bank's pooled moments: H_e = n / (n + tau) H~_e + tau / (n + tau) H~_pool + damp I, with
//                             H~ scaled to a unit mean diagonal. Any bank (gate, up or down) feeds it its own inputs.
//   iso_var_factor            the row-scale correction (w^T H w / q^T H q)^(alpha / 2) restoring the output variance
//                             of a coded row (the vocabulary head).
// Without moments the coder runs with H' = I (nearest level, refit of scales and tiers under the plain squared error).
// The result never depends on the thread count.
#include "core/iu4_gptq.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"
#include "strix/weight/host_lowbit_gptq.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::weight::rot_lut::calib {

using lowbit::gptq::detail::parallel_for;

inline constexpr double kIdentityBound = 1.0e-5;
inline constexpr double kDefaultDamp = 0.005;
inline constexpr double kIsoVarAlpha = 0.75;

// Shrinkage strength of a routed bank by input width (rows of the bank's own input that count as much as the pool).
constexpr double cone_tau(std::size_t k) noexcept { return k >= 2048U ? 512.0 : 128.0; }

// ---------------------------------------------------------------------------------------------------------------------
// Moments.

// h += weight * x x^T (lower triangle, k x k row-major).
inline void accumulate_weighted(const float* x, std::size_t k, double weight, std::vector<double>& h) {
    if (h.size() != k * k) h.assign(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        const double a = weight * static_cast<double>(x[i]);
        if (a == 0.0) continue;
        double* hi = h.data() + i * k;
        for (std::size_t j = 0; j <= i; ++j) hi[j] += a * static_cast<double>(x[j]);
    }
}

// Weight of a final hidden row for the vocabulary head: 1 - sum p^2 over the output distribution.
inline double softmax_uncertainty(const float* probabilities, std::size_t n) noexcept {
    double sum = 0.0;
    for (std::size_t v = 0; v < n; ++v) sum += static_cast<double>(probabilities[v]) * static_cast<double>(probabilities[v]);
    return std::max(0.0, 1.0 - sum);
}

struct Factor {
    std::size_t k = 0;
    std::vector<double> h;           // damped moments, full and symmetric
    std::vector<double> u;           // upper, h^-1 = u^T u
    std::vector<std::uint8_t> dead;  // inputs with a zero diagonal before damping
    double identity_error = 0.0;     // max |u^T u h - I|
};

// h: k x k with the lower triangle filled. damp is relative to the mean diagonal (0 for moments already damped).
inline Factor verified_inverse_factor(std::vector<double> h, std::size_t k, double damp = kDefaultDamp, unsigned threads = 1U,
                                      double bound = kIdentityBound) {
    if (k == 0U || h.size() != k * k) throw std::invalid_argument("rot-lut calib: moments must be K x K");
    Factor f;
    f.k = k;
    f.dead.assign(k, 0U);
    double mean = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < i; ++j) h[j * k + i] = h[i * k + j];
        if (h[i * k + i] == 0.0) {
            h[i * k + i] = 1.0;
            f.dead[i] = 1U;
        }
        mean += h[i * k + i];
    }
    mean /= static_cast<double>(k);
    for (std::size_t i = 0; i < k; ++i) h[i * k + i] += damp * mean;
    f.h = h;
    core::gptq::cholesky_lower(h, k);  // h = L L^T
    // Column c of L^-1 (rows >= c), contiguous; then h^-1[i][j] = sum over p >= max(i, j) of Linv[p][i] Linv[p][j].
    std::vector<double> li(k * k, 0.0), hinv(k * k, 0.0);
    parallel_for(k, threads, [&](std::size_t c) {
        double* y = li.data() + c * k;
        y[c] = 1.0 / h[c * k + c];
        for (std::size_t i = c + 1U; i < k; ++i) {
            double acc = 0.0;
            const double* row = h.data() + i * k;
            for (std::size_t p = c; p < i; ++p) acc += row[p] * y[p];
            y[i] = -acc / row[i];
        }
    });
    parallel_for(k, threads, [&](std::size_t i) {
        const double* ci = li.data() + i * k;
        for (std::size_t j = 0; j <= i; ++j) {
            const double* cj = li.data() + j * k;
            double acc = 0.0;
            for (std::size_t p = i; p < k; ++p) acc += ci[p] * cj[p];
            hinv[i * k + j] = acc;  // row i is written by slice i only; the upper half is filled below
        }
    });
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < i; ++j) hinv[j * k + i] = hinv[i * k + j];
    core::gptq::cholesky_lower(hinv, k);  // h^-1 = M M^T, U = M^T
    f.u.assign(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = i; j < k; ++j) f.u[i * k + j] = hinv[j * k + i];
    // The check: T = U h (row p = sum over q >= p of U[p][q] h[q]), then row i of U^T T = sum over p <= i of U[p][i] T[p].
    std::vector<double> t(k * k, 0.0), worst(k, 0.0);
    parallel_for(k, threads, [&](std::size_t p) {
        double* tp = t.data() + p * k;
        for (std::size_t q = p; q < k; ++q) {
            const double a = f.u[p * k + q];
            const double* hq = f.h.data() + q * k;
            for (std::size_t j = 0; j < k; ++j) tp[j] += a * hq[j];
        }
    });
    parallel_for(k, threads, [&](std::size_t i) {
        std::vector<double> row(k, 0.0);
        for (std::size_t p = 0; p <= i; ++p) {
            const double a = f.u[p * k + i];
            const double* tp = t.data() + p * k;
            for (std::size_t j = 0; j < k; ++j) row[j] += a * tp[j];
        }
        row[i] -= 1.0;
        double m = 0.0;
        for (const double v : row) m = std::max(m, std::isfinite(v) ? std::fabs(v) : HUGE_VAL);
        worst[i] = m;
    });
    f.identity_error = *std::max_element(worst.begin(), worst.end());
    if (!(f.identity_error < bound))
        throw std::runtime_error("rot-lut calib: inverse factor fails |U^T U H - I| < bound (" +
                                 std::to_string(f.identity_error) + "); raise damp");
    return f;
}

// Per-expert squared-gate moments of one routed bank with shrinkage towards the bank's pooled moments.
class RoutedConeMoments {
public:
    RoutedConeMoments(std::size_t experts, std::size_t k) : k_(k), raw_(experts), count_(experts, 0U) {
        if (experts == 0U || k == 0U) throw std::invalid_argument("rot-lut calib: empty routed bank");
    }
    [[nodiscard]] std::size_t experts() const noexcept { return raw_.size(); }
    [[nodiscard]] std::size_t width() const noexcept { return k_; }
    [[nodiscard]] std::uint64_t rows(std::size_t expert) const { return count_.at(expert); }
    [[nodiscard]] std::uint64_t pooled_rows() const noexcept { return pooled_rows_; }

    // One input row of the bank, whoever it was routed to (the pool every expert borrows from).
    void add_pooled(const float* x) {
        accumulate_weighted(x, k_, 1.0, pooled_);
        ++pooled_rows_;
    }
    // One row routed to `expert` with router weight `gate`: gate^2 x x^T.
    void add_routed(std::size_t expert, double gate, const float* x) {
        accumulate_weighted(x, k_, gate * gate, raw_.at(expert));
        ++count_[expert];
    }
    // Shrunk, damped moments of one expert: full, symmetric, unit mean diagonal before the damp term.
    [[nodiscard]] std::vector<double> shrunk(std::size_t expert, double tau, double damp = kDefaultDamp) const {
        if (pooled_rows_ == 0U) throw std::runtime_error("rot-lut calib: routed bank without pooled rows");
        if (!(tau >= 0.0) || !(damp >= 0.0)) throw std::invalid_argument("rot-lut calib: tau and damp must be >= 0");
        const auto mean_diagonal = [this](const std::vector<double>& h) {
            double sum = 0.0;
            for (std::size_t i = 0; i < k_; ++i) sum += h[i * k_ + i];
            return sum / static_cast<double>(k_);
        };
        const double pool_mean = mean_diagonal(pooled_);
        if (!(pool_mean > 0.0)) throw std::runtime_error("rot-lut calib: routed bank pooled moments are zero");
        const auto& raw = raw_.at(expert);
        const double raw_mean = raw.empty() ? 0.0 : mean_diagonal(raw);
        const double n = raw_mean > 0.0 ? static_cast<double>(count_[expert]) : 0.0;
        const double own = n + tau > 0.0 ? n / (n + tau) : 0.0;
        const double a = raw_mean > 0.0 ? own / raw_mean : 0.0, b = (1.0 - own) / pool_mean;
        std::vector<double> h(k_ * k_);
        for (std::size_t i = 0; i < k_; ++i)
            for (std::size_t j = 0; j <= i; ++j) {
                const double v = (a != 0.0 ? a * raw[i * k_ + j] : 0.0) + b * pooled_[i * k_ + j];
                h[i * k_ + j] = h[j * k_ + i] = v;
            }
        for (std::size_t i = 0; i < k_; ++i) h[i * k_ + i] += damp;
        return h;
    }

private:
    std::size_t k_;
    std::vector<std::vector<double>> raw_;
    std::vector<std::uint64_t> count_;
    std::vector<double> pooled_;
    std::uint64_t pooled_rows_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------------
// Levels.

namespace detail {

// The signed levels of a table in ascending order with their codes.
template <unsigned Bits>
struct Levels {
    using S = Storage<Bits>;
    static constexpr unsigned count = 2U * S::levels;
    std::array<double, count> value{};
    std::array<std::uint8_t, count> code{};

    explicit Levels(const Header<Bits>& h) {
        for (unsigned i = 0; i < S::levels; ++i) {
            value[S::levels - 1U - i] = -static_cast<double>(h.table[i]);
            code[S::levels - 1U - i] = static_cast<std::uint8_t>(S::sign_bit | i);
            value[S::levels + i] = static_cast<double>(h.table[i]);
            code[S::levels + i] = static_cast<std::uint8_t>(i);
        }
    }
    // Largest index whose level is <= x, clamped to [0, count - 2]: x lies between it and the next (or outside both).
    [[nodiscard]] unsigned below(double x) const noexcept {
        unsigned lo = 0, hi = count - 1U;
        while (hi - lo > 1U) {
            const unsigned mid = (lo + hi) / 2U;
            if (value[mid] <= x) lo = mid;
            else hi = mid;
        }
        return lo;
    }
    [[nodiscard]] unsigned nearest(double x) const noexcept {
        const unsigned lo = below(x);
        return x - value[lo] <= value[lo + 1U] - x ? lo : lo + 1U;
    }
};

inline double generalised_gaussian_kurtosis(double beta) noexcept {
    return std::exp(std::lgamma(5.0 / beta) + std::lgamma(1.0 / beta) - 2.0 * std::lgamma(3.0 / beta));
}
// Shape whose kurtosis is the given one (2 = Gaussian, 1 = Laplacian), within [0.7, 4].
inline double shape_for_kurtosis(double kurtosis) noexcept {
    double lo = 0.7, hi = 4.0;
    if (!(kurtosis < generalised_gaussian_kurtosis(lo))) return lo;
    if (!(kurtosis > generalised_gaussian_kurtosis(hi))) return hi;
    for (unsigned i = 0; i < 60U; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (generalised_gaussian_kurtosis(mid) > kurtosis) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}
// Lloyd-Max magnitudes of the density exp(-x^beta), x >= 0 (arbitrary unit).
inline std::vector<double> lloyd_max_magnitudes(double beta, unsigned levels) {
    constexpr unsigned kGrid = 8192U;
    const double top = std::pow(36.0, 1.0 / beta), step = top / kGrid;
    std::vector<double> x(kGrid), p(kGrid), c(levels);
    for (unsigned i = 0; i < kGrid; ++i) {
        x[i] = (i + 0.5) * step;
        p[i] = std::exp(-std::pow(x[i], beta));
    }
    const double start = std::pow(6.0, 1.0 / beta);
    for (unsigned l = 0; l < levels; ++l) c[l] = start * (l + 0.5) / levels;
    for (unsigned it = 0; it < 400U; ++it) {
        unsigned l = 0;
        double num = 0.0, den = 0.0;
        std::vector<double> next = c;
        for (unsigned i = 0; i < kGrid; ++i) {
            while (l + 1U < levels && x[i] > 0.5 * (c[l] + c[l + 1U])) {
                if (den > 0.0) next[l] = num / den;
                num = den = 0.0;
                ++l;
            }
            num += x[i] * p[i];
            den += p[i];
        }
        if (den > 0.0) next[l] = num / den;
        c = std::move(next);
    }
    return c;
}
// Real magnitudes -> strictly increasing int8 with the largest at 127.
template <unsigned Bits>
inline Header<Bits> integer_table(const std::vector<double>& magnitudes) {
    Header<Bits> h;
    const double top = *std::max_element(magnitudes.begin(), magnitudes.end());
    if (!(top > 0.0)) throw std::invalid_argument("rot-lut calib: empty level table");
    int previous = 0;
    for (unsigned i = 0; i < Storage<Bits>::levels; ++i) {
        const int room = 127 - static_cast<int>(Storage<Bits>::levels - 1U - i);
        const int v = std::clamp(static_cast<int>(std::lround(127.0 * magnitudes[i] / top)), previous + 1, room);
        h.table[i] = static_cast<std::int8_t>(v);
        previous = v;
    }
    return h;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------------------
// Row coder.

struct Options {
    bool feedback = true;     // (A) needs a Factor
    bool refit = true;        // (B)
    unsigned cd_sweeps = 3U;  // (C), each preceded by (B)
};

// Output error (q - w)^T H (q - w) of one row after each stage: after the coding pass, then after every refit and
// every descent sweep in turn. Never increasing.
struct RowTrace {
    std::vector<double> error;
};

namespace detail {

template <unsigned Bits>
class RowCoder {
    using S = Storage<Bits>;

public:
    // h: full k x k (factor->h) or null with `diagonal` (k entries; null = identity).
    RowCoder(const Header<Bits>& header, std::size_t k, const Factor* factor, const double* diagonal,
             const std::vector<std::uint32_t>& order, const Options& options)
        : levels_(header), k_(k), factor_(factor), diagonal_(diagonal), order_(order), options_(options),
          w_(k), work_(k), level_(k), error_(k), g_(k), a_(k), ha_(k), index_(k), tier_(k / kGroup) {}

    void run(const float* source, std::uint8_t* tiles, float& row_scale, RowTrace* trace) {
        double peak = 0.0;
        for (std::size_t j = 0; j < k_; ++j) {
            w_[j] = static_cast<double>(source[j]);
            if (!std::isfinite(w_[j])) throw std::invalid_argument("rot-lut calib: non-finite weight");
            peak = std::max(peak, std::fabs(w_[j]));
        }
        scale_ = static_cast<float>(peak / levels_.value[Levels<Bits>::count - 1U]);
        if (trace) trace->error.clear();
        if (peak == 0.0 || !(scale_ > 0.0F)) {  // an all-zero (or underflowing) row: scale 0 codes every weight as 0
            scale_ = 0.0F;
            std::fill(index_.begin(), index_.end(), static_cast<std::uint8_t>(S::levels));
            std::fill(tier_.begin(), tier_.end(), std::uint8_t{0});
        } else {
            code_pass();
            gradient();
            if (trace) trace->error.push_back(error());
            for (unsigned sweep = 0; sweep < options_.cd_sweeps || (sweep == 0U && options_.refit); ++sweep) {
                if (options_.refit) {
                    refit_scale();
                    refit_tiers();
                    refit_scale();
                    gradient();
                    if (trace) trace->error.push_back(error());
                }
                if (sweep < options_.cd_sweeps) {
                    descend();
                    if (trace) trace->error.push_back(error());
                }
            }
        }
        row_scale = scale_;
        for (std::size_t j = 0; j < k_; ++j)
            S::set_code(tiles + j / kTile * S::tile_bytes, static_cast<unsigned>(j % kTile), levels_.code[index_[j]]);
        for (std::size_t g = 0; g < k_ / kGroup; ++g)
            S::set_tier(tiles + g / kGroups * S::tile_bytes, static_cast<unsigned>(g % kGroups), tier_[g]);
    }

private:
    [[nodiscard]] double weight(std::size_t j) const noexcept {
        return factor_ ? factor_->h[j * k_ + j] : diagonal_ ? diagonal_[j] : 1.0;
    }
    [[nodiscard]] double sigma(std::size_t group) const noexcept {
        return static_cast<double>(scale_) * static_cast<double>(tier_value(tier_[group]));
    }
    // y += a * H[i] (a row of the symmetric moments).
    void axpy_row(double a, std::size_t i, std::vector<double>& y) const noexcept {
        if (factor_) {
            const double* row = factor_->h.data() + i * k_;
            for (std::size_t j = 0; j < k_; ++j) y[j] += a * row[j];
        } else {
            y[i] += a * weight(i);
        }
    }
    // Tier of a group for the given (error-updated) values: least diagonal-weighted error, ties to the larger scale.
    [[nodiscard]] std::uint8_t choose_tier(const double* values, std::size_t first) const noexcept {
        double best = HUGE_VAL;
        std::uint8_t tier = 0;
        for (unsigned t = 0; t < kTiers; ++t) {
            const double s = static_cast<double>(scale_) * static_cast<double>(tier_value(t));
            double e = 0.0;
            for (std::size_t j = first; j < first + kGroup; ++j) {
                const double d = values[j] - s * levels_.value[levels_.nearest(values[j] / s)];
                e += weight(j) * d * d;
            }
            if (e < best) {
                best = e;
                tier = static_cast<std::uint8_t>(t);
            }
        }
        return tier;
    }
    // (A): ascending K; with a factor the rounding error of each column moves onto the columns not coded yet.
    void code_pass() {
        work_ = w_;
        const bool feedback = options_.feedback && factor_ != nullptr;
        for (std::size_t i = 0; i < k_; ++i) {
            if (i % kGroup == 0U) tier_[i / kGroup] = choose_tier(work_.data(), i);
            const double s = sigma(i / kGroup);
            index_[i] = static_cast<std::uint8_t>(levels_.nearest(work_[i] / s));
            if (!feedback) continue;
            const double* ui = factor_->u.data() + i * k_;
            const double err = (work_[i] - s * levels_.value[index_[i]]) / ui[i];
            for (std::size_t j = i + 1U; j < k_; ++j) work_[j] -= err * ui[j];
        }
    }
    // error_ = q - w and g_ = H error_ for the current codes, tiers and scale.
    void gradient() {
        std::fill(g_.begin(), g_.end(), 0.0);
        for (std::size_t j = 0; j < k_; ++j) {
            level_[j] = levels_.value[index_[j]];
            error_[j] = sigma(j / kGroup) * level_[j] - w_[j];
        }
        for (std::size_t j = 0; j < k_; ++j)
            if (error_[j] != 0.0) axpy_row(error_[j], j, g_);
        energy_ = std::inner_product(error_.begin(), error_.end(), g_.begin(), 0.0);
    }
    [[nodiscard]] double error() const noexcept { return std::max(0.0, energy_); }

    // (B) scale: q = s a, a = tier * level. E(s) = const - 2 s (a^T H w) + s^2 (a^T H a).
    void refit_scale() {
        std::fill(ha_.begin(), ha_.end(), 0.0);
        for (std::size_t j = 0; j < k_; ++j) {
            a_[j] = static_cast<double>(tier_value(tier_[j / kGroup])) * levels_.value[index_[j]];
            axpy_row(a_[j], j, ha_);
        }
        // H w = H (s a) - g
        double b = 0.0, c = 0.0;
        const double s = static_cast<double>(scale_);
        for (std::size_t j = 0; j < k_; ++j) {
            b += a_[j] * (s * ha_[j] - g_[j]);
            c += a_[j] * ha_[j];
        }
        if (!(c > 0.0) || !(b > 0.0)) return;
        const auto next = static_cast<float>(b / c);
        const double n = static_cast<double>(next);
        if (!(next > 0.0F) || !std::isfinite(next)) return;
        const double delta = (n * n - s * s) * c - 2.0 * (n - s) * b;
        if (!(delta < 0.0)) return;
        for (std::size_t j = 0; j < k_; ++j) g_[j] += (n - s) * ha_[j];
        energy_ += delta;
        scale_ = next;
    }
    // (B) tiers: for one group with levels u, E(alpha) = const + 2 s alpha u^T H r + s^2 alpha^2 u^T H u, r the error
    // without the group. All sixteen tiers are evaluated; the current one stays unless another is strictly lower.
    void refit_tiers() {
        const double s = static_cast<double>(scale_);
        for (std::size_t g = 0; g < k_ / kGroup; ++g) {
            const std::size_t first = g * kGroup;
            std::fill(ha_.begin(), ha_.end(), 0.0);
            for (std::size_t j = first; j < first + kGroup; ++j) axpy_row(levels_.value[index_[j]], j, ha_);
            const double current = static_cast<double>(tier_value(tier_[g]));
            double p = 0.0, c = 0.0;
            for (std::size_t j = first; j < first + kGroup; ++j) {
                const double u = levels_.value[index_[j]];
                p += u * (g_[j] - s * current * ha_[j]);
                c += u * ha_[j];
            }
            const auto cost = [&](double alpha) { return 2.0 * s * alpha * p + s * s * alpha * alpha * c; };
            double best = cost(current);
            std::uint8_t tier = tier_[g];
            for (unsigned t = 0; t < kTiers; ++t) {
                const double e = cost(static_cast<double>(tier_value(t)));
                if (e < best) {
                    best = e;
                    tier = static_cast<std::uint8_t>(t);
                }
            }
            if (tier == tier_[g]) continue;
            const double step = s * (static_cast<double>(tier_value(tier)) - current);
            for (std::size_t j = 0; j < k_; ++j) g_[j] += step * ha_[j];
            energy_ += best - cost(current);
            tier_[g] = tier;
        }
    }
    // (C): one sweep in descending input energy. Moving coordinate i by delta changes the error by
    // 2 delta g_i + delta^2 H_ii; the best level is one of the two around the unconstrained optimum.
    void descend() {
        for (const std::uint32_t i : order_) {
            const double s = sigma(i / kGroup), hii = weight(i);
            if (!(s > 0.0) || !(hii > 0.0)) continue;
            const double here = levels_.value[index_[i]];
            const unsigned lo = levels_.below(here - g_[i] / (hii * s));
            double best = 0.0;
            unsigned pick = index_[i];
            for (unsigned candidate = lo; candidate <= lo + 1U; ++candidate) {
                const double delta = s * (levels_.value[candidate] - here);
                const double change = 2.0 * delta * g_[i] + delta * delta * hii;
                if (change < best) {
                    best = change;
                    pick = candidate;
                }
            }
            if (pick == index_[i]) continue;
            axpy_row(s * (levels_.value[pick] - here), i, g_);
            energy_ += best;
            index_[i] = static_cast<std::uint8_t>(pick);
        }
    }

    Levels<Bits> levels_;
    std::size_t k_;
    const Factor* factor_;
    const double* diagonal_;
    const std::vector<std::uint32_t>& order_;
    Options options_;
    std::vector<double> w_, work_, level_, error_, g_, a_, ha_;
    std::vector<std::uint8_t> index_, tier_;
    float scale_ = 0.0F;
    double energy_ = 0.0;
};

}  // namespace detail

// Rows of w_rot (n x k, rotated basis) -> image. factor: the verified factor of the rotated moments, or null to code
// under `diagonal` (k input energies, or null for the plain squared error). traces (optional) receives one per row.
template <unsigned Bits>
inline Image<Bits> quantise(const float* w_rot, std::size_t n, std::size_t k, const Header<Bits>& header,
                            const Factor* factor = nullptr, const double* diagonal = nullptr, const Options& options = {},
                            unsigned threads = 1U, std::vector<RowTrace>* traces = nullptr) {
    if (!w_rot) throw std::invalid_argument("rot-lut calib: no weights");
    if (factor && factor->k != k) throw std::invalid_argument("rot-lut calib: factor width");
    Image<Bits> image(header, n, k);
    std::vector<std::uint32_t> order(k);
    std::iota(order.begin(), order.end(), 0U);
    const auto energy = [&](std::uint32_t j) { return factor ? factor->h[j * k + j] : diagonal ? diagonal[j] : 1.0; };
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return energy(a) > energy(b); });
    if (traces) traces->assign(n, {});
    const unsigned nt = static_cast<unsigned>(std::max<std::size_t>(1U, std::min<std::size_t>(threads, n)));
    parallel_for(nt, nt, [&](std::size_t slice) {
        detail::RowCoder<Bits> coder(header, k, factor, diagonal, order, options);
        for (std::size_t row = slice; row < n; row += nt)
            coder.run(w_rot + row * k, image.tile(row, 0), image.row_scale[row], traces ? &(*traces)[row] : nullptr);
    });
    return image;
}

// (q - w)^T H (q - w) of one row; h full k x k symmetric, or null for the plain squared error.
inline double output_error(const float* w, const float* q, std::size_t k, const double* h) {
    std::vector<double> e(k);
    for (std::size_t j = 0; j < k; ++j) e[j] = static_cast<double>(q[j]) - static_cast<double>(w[j]);
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        if (!h) {
            sum += e[i] * e[i];
            continue;
        }
        double acc = 0.0;
        for (std::size_t j = 0; j < k; ++j) acc += h[i * k + j] * e[j];
        sum += e[i] * acc;
    }
    return sum;
}

// Level table for a tensor. Start: the Lloyd-Max grid of the generalised Gaussian whose kurtosis is that of the
// weights divided by the RMS of their 32-group. Then `iterations` rounds of: code sampled rows under the plain squared
// error, replace every magnitude by its least-squares value, renormalise to 127. The table with the least error wins.
template <unsigned Bits>
inline Header<Bits> fit_table(const float* w_rot, std::size_t n, std::size_t k, unsigned iterations = 6U,
                              std::size_t sample_rows = 128U) {
    using S = Storage<Bits>;
    if (!w_rot || n == 0U || !admits(k)) throw std::invalid_argument("rot-lut calib: table fit needs n x k rows, K % 256 == 0");
    const std::size_t stride = std::max<std::size_t>(1U, n / std::max<std::size_t>(1U, sample_rows));
    std::vector<float> rows;
    for (std::size_t r = 0; r < n; r += stride) rows.insert(rows.end(), w_rot + r * k, w_rot + (r + 1U) * k);
    const std::size_t count = rows.size() / k;
    double m2 = 0.0, m4 = 0.0, used = 0.0;
    for (std::size_t first = 0; first < rows.size(); first += kGroup) {
        double energy = 0.0;
        for (std::size_t j = first; j < first + kGroup; ++j) energy += static_cast<double>(rows[j]) * static_cast<double>(rows[j]);
        if (!(energy > 0.0)) continue;
        const double inv = static_cast<double>(kGroup) / energy;
        for (std::size_t j = first; j < first + kGroup; ++j) {
            const double x2 = static_cast<double>(rows[j]) * static_cast<double>(rows[j]) * inv;
            m2 += x2;
            m4 += x2 * x2;
        }
        used += kGroup;
    }
    if (!(used > 0.0) || !(m2 > 0.0)) return detail::integer_table<Bits>(detail::lloyd_max_magnitudes(2.0, S::levels));
    const double kurtosis = (m4 / used) / ((m2 / used) * (m2 / used));
    auto header = detail::integer_table<Bits>(detail::lloyd_max_magnitudes(detail::shape_for_kurtosis(kurtosis), S::levels));
    Header<Bits> best = header;
    double best_error = HUGE_VAL;
    Options options;
    options.feedback = false;
    options.cd_sweeps = 1U;
    for (unsigned it = 0; it <= iterations; ++it) {
        const auto image = quantise<Bits>(rows.data(), count, k, header, nullptr, nullptr, options);
        std::array<double, S::levels> num{}, den{};
        double error = 0.0;
        for (std::size_t r = 0; r < count; ++r)
            for (std::size_t j = 0; j < k; ++j) {
                const unsigned code = image.code(r, j);
                const double s = static_cast<double>(image.row_scale[r]) * static_cast<double>(tier_value(image.tier(r, j)));
                const double w = static_cast<double>(rows[r * k + j]);
                const double d = s * static_cast<double>(header.level(code)) - w;
                error += d * d;
                num[code & S::index_mask] += std::fabs(w) * s;
                den[code & S::index_mask] += s * s;
            }
        if (error < best_error) {
            best_error = error;
            best = header;
        }
        std::vector<double> magnitudes(S::levels);
        for (unsigned i = 0; i < S::levels; ++i)
            magnitudes[i] = den[i] > 0.0 ? num[i] / den[i] : static_cast<double>(header.table[i]);
        const auto next = detail::integer_table<Bits>(magnitudes);
        if (next.table == header.table) break;
        header = next;
    }
    return best;
}

// Row-scale correction restoring the output variance of a coded row: (w^T H w / q^T H q)^(alpha / 2). h as in
// output_error. 1 when either energy is zero.
inline double iso_var_factor(const float* w, const float* q, std::size_t k, const double* h, double alpha = kIsoVarAlpha) {
    const std::vector<float> zero(k, 0.0F);
    const double ew = output_error(zero.data(), w, k, h), eq = output_error(zero.data(), q, k, h);
    if (!(ew > 0.0) || !(eq > 0.0)) return 1.0;
    return std::pow(ew / eq, 0.5 * alpha);
}
// Applies iso_var_factor to every row scale of an image of w_rot. Returns the mean factor.
template <unsigned Bits>
inline double iso_var_head(Image<Bits>& image, const float* w_rot, const double* h, double alpha = kIsoVarAlpha,
                           unsigned threads = 1U) {
    const std::size_t n = image.rows, k = image.columns;
    std::vector<double> factors(n, 1.0);
    parallel_for(n, threads, [&](std::size_t row) {
        std::vector<float> q(k);
        image.dequantise_row(row, q.data());
        factors[row] = iso_var_factor(w_rot + row * k, q.data(), k, h, alpha);
        image.row_scale[row] = static_cast<float>(static_cast<double>(image.row_scale[row]) * factors[row]);
    });
    return std::accumulate(factors.begin(), factors.end(), 0.0) / static_cast<double>(n);
}

}  // namespace strix::weight::rot_lut::calib

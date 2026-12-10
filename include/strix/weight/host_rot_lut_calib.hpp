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
//   quantise                  per row: (A) error-fed coding in ascending K through U (each input's rounding error is
//                             fed forward to the inputs not yet coded), the tier of a group chosen when the group is
//                             reached; (B) the closed-form H'-weighted refit of the row scale and of
//                             every group tier; (C) coordinate descent sweeps in descending input energy, each step
//                             accepted only when it lowers the output error. (B) and (C) alternate cd_sweeps times and
//                             the output error never rises from one stage to the next (RowTrace records it).
//   RoutedConeMoments         per-expert moments of a routed bank, weighted by the squared gate, shrunk towards the
//                             bank's pooled moments: H_e = n / (n + tau) H~_e + tau / (n + tau) H~_pool + damp I, with
//                             H~ scaled to a unit mean diagonal. Any bank (gate, up or down) feeds it its own inputs.
//   iso_var_factor            the row-scale correction (w^T H w / q^T H q)^(alpha / 2) restoring the output variance
//                             of a coded row (the vocabulary head).
//   stream_routed_bank        the same moments for a bank too large to hold at once: expert windows sized from a byte
//                             budget that also reserves the inverse factor's working set, the calibration rows replayed
//                             once per window (each replay checked against the first by row count and checksum), one
//                             shrunk matrix alive at a time.
// Without moments the coder runs with H' = I (nearest level, refit of scales and tiers under the plain squared error).
// The result never depends on the thread count nor on the instruction set: the element-wise loops (axpy forms) run as
// separate multiply and add on 2, 4 or 8 doubles at a time, every reduction keeps its sequential order, and no
// multiply-add is fused. STRIX_ROT_LUT_CALIB_SCALAR selects the plain loops instead of the dispatched ones.
// Contraction. Every sum below chooses stored bytes, so a fused multiply-add would change the image wherever the target
// has one (x86-64-v3, -march=native, aarch64). The body of this header turns contraction off itself (Clang:
// STDC FP_CONTRACT OFF, honoured unless the build passes -ffp-contract=fast; GCC: optimize("fp-contract=off")) and holds
// no sum inside a standard algorithm, whose body would follow the flags of its own header. core::gptq::cholesky_lower
// (core/iu4_gptq.hpp) is outside that scope: every target that includes this header builds with -ffp-contract=off
// (/fp:strict under MSVC), and the strix-rot-lut-calib-fma-hash test compares the image of a build with FMA available
// against the baseline one.
#include "core/iu4_gptq.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"
#include "strix/weight/host_lowbit_gptq.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__clang__)
#pragma float_control(push)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

namespace strix::weight::rot_lut::calib {

using lowbit::gptq::detail::parallel_for;

inline constexpr double kIdentityBound = 1.0e-5;
inline constexpr double kDefaultDamp = 0.005;
inline constexpr double kIsoVarAlpha = 0.75;

// Shrinkage strength of a routed bank by input width (rows of the bank's own input that count as much as the pool).
constexpr double cone_tau(std::size_t k) noexcept { return k >= 2048U ? 512.0 : 128.0; }

// ---------------------------------------------------------------------------------------------------------------------
// Moments.

namespace detail {

// y[j] += a * x[j], j < n: a separate multiply and add per element (never fused), so any vector width gives the same
// bits; x and y must not overlap. GNU-compatible compilers build the loop with the vectoriser on and contraction off
// (at -O2 the cheap cost model would otherwise leave an out-of-line loop of unknown trip count scalar), and on x86-64
// ELF with ifunc also for AVX2 and AVX-512F, the CPU picking the widest at load.
#if !defined(STRIX_ROT_LUT_CALIB_SCALAR) && defined(__GNUC__)
#if defined(__x86_64__) && defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && defined(__has_attribute)
#if __has_attribute(target_clones)
#define STRIX_ROT_LUT_CALIB_CLONES 1
#endif
#endif
#if defined(STRIX_ROT_LUT_CALIB_CLONES) && defined(__clang__)
#define STRIX_ROT_LUT_CALIB_KERNEL __attribute__((target_clones("avx512f", "avx2", "default")))  // never inlined
#elif defined(STRIX_ROT_LUT_CALIB_CLONES)
#define STRIX_ROT_LUT_CALIB_KERNEL     __attribute__((noinline, target_clones("avx512f", "avx2", "default"), optimize("O3", "fp-contract=off")))
#elif defined(__clang__)
#define STRIX_ROT_LUT_CALIB_KERNEL __attribute__((noinline))
#else
#define STRIX_ROT_LUT_CALIB_KERNEL __attribute__((noinline, optimize("O3", "fp-contract=off")))
#endif
STRIX_ROT_LUT_CALIB_KERNEL inline void axpy(double a, const double* __restrict x, double* __restrict y, std::size_t n) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    for (std::size_t j = 0; j < n; ++j) y[j] += a * x[j];
}
#undef STRIX_ROT_LUT_CALIB_KERNEL
#ifdef STRIX_ROT_LUT_CALIB_CLONES
inline constexpr const char* kKernelVariant = "target_clones(avx512f,avx2,default)";
#else
inline constexpr const char* kKernelVariant = "vectorised";
#endif
#else
inline void axpy(double a, const double* x, double* y, std::size_t n) noexcept {
    for (std::size_t j = 0; j < n; ++j) y[j] += a * x[j];
}
inline constexpr const char* kKernelVariant = "scalar";
#endif

// Row i of a lower triangle starts at tri(i) in the packed layout and at i * k in the full one.
constexpr std::size_t tri(std::size_t i) noexcept { return i * (i + 1U) / 2U; }

// h += weight * x x^T over the lower triangle; row(i) is the start of row i of h, xd the row converted to double.
template <class RowStart>
inline void accumulate_lower(const double* xd, std::size_t k, double weight, double* h, const RowStart& row) noexcept {
    for (std::size_t i = 0; i < k; ++i) {
        const double a = weight * xd[i];
        if (a == 0.0) continue;
        axpy(a, xd, h + row(i), i + 1U);
    }
}

inline void widen(const float* x, std::size_t k, std::vector<double>& xd) {
    xd.resize(k);
    for (std::size_t j = 0; j < k; ++j) xd[j] = static_cast<double>(x[j]);
}

}  // namespace detail

// Name of the element-wise kernel build in use: "scalar", "vectorised" (one build) or the dispatched clones.
[[nodiscard]] constexpr const char* kernel_variant() noexcept { return detail::kKernelVariant; }

// h += weight * x x^T (lower triangle, k x k row-major).
inline void accumulate_weighted(const float* x, std::size_t k, double weight, std::vector<double>& h) {
    if (h.size() != k * k) h.assign(k * k, 0.0);
    std::vector<double> xd;
    detail::widen(x, k, xd);
    detail::accumulate_lower(xd.data(), k, weight, h.data(), [k](std::size_t i) { return i * k; });
}
// The same into a packed lower triangle (k (k + 1) / 2 entries, row i at i (i + 1) / 2); identical sums per entry.
inline void accumulate_weighted_packed(const float* x, std::size_t k, double weight, std::vector<double>& h) {
    if (h.size() != detail::tri(k)) h.assign(detail::tri(k), 0.0);
    std::vector<double> xd;
    detail::widen(x, k, xd);
    detail::accumulate_lower(xd.data(), k, weight, h.data(), [](std::size_t i) { return detail::tri(i); });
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

// Bytes verified_inverse_factor holds at its peak besides the k x k moments it is passed (moved in): three more k x k
// matrices (the damped copy kept in Factor::h, L^-1 and the inverse while L is alive; later Factor::h, the inverse /
// Factor::u and the check product), one k row of the check per thread and the k per-row maxima.
constexpr std::uint64_t inverse_factor_bytes(std::size_t k, unsigned threads = 1U) noexcept {
    const std::uint64_t kk = static_cast<std::uint64_t>(k);
    return (3U * kk * kk + (static_cast<std::uint64_t>(threads == 0U ? 1U : threads) + 1U) * kk) * sizeof(double);
}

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
    // L and L^-1 are not read again: free them before U and the check allocate (inverse_factor_bytes is this peak).
    std::vector<double>().swap(li);
    std::vector<double>().swap(h);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < i; ++j) hinv[j * k + i] = hinv[i * k + j];
    core::gptq::cholesky_lower(hinv, k);  // h^-1 = M M^T, U = M^T
    f.u.assign(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = i; j < k; ++j) f.u[i * k + j] = hinv[j * k + i];
    std::vector<double>().swap(hinv);
    // The check: T = U h (row p = sum over q >= p of U[p][q] h[q]), then row i of U^T T = sum over p <= i of U[p][i] T[p].
    std::vector<double> t(k * k, 0.0), worst(k, 0.0);
    parallel_for(k, threads, [&](std::size_t p) {
        double* tp = t.data() + p * k;
        for (std::size_t q = p; q < k; ++q) {
            const double a = f.u[p * k + q];
            const double* hq = f.h.data() + q * k;
            detail::axpy(a, hq, tp, k);
        }
    });
    parallel_for(k, threads, [&](std::size_t i) {
        std::vector<double> row(k, 0.0);
        for (std::size_t p = 0; p <= i; ++p) {
            const double a = f.u[p * k + i];
            const double* tp = t.data() + p * k;
            detail::axpy(a, tp, row.data(), k);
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

// Per-expert squared-gate moments of one routed bank with shrinkage towards the bank's pooled moments. Raw and pooled
// moments are packed lower triangles allocated on the first row (an expert that gets none holds nothing). Only the
// experts of the current window [first, first + count) are kept; the default window is the whole bank.
class RoutedConeMoments {
public:
    RoutedConeMoments(std::size_t experts, std::size_t k) : RoutedConeMoments(experts, k, 0U, experts) {}
    RoutedConeMoments(std::size_t experts, std::size_t k, std::size_t first, std::size_t count) : k_(k), experts_(experts) {
        if (experts == 0U || k == 0U) throw std::invalid_argument("rot-lut calib: empty routed bank");
        set_window(first, count);
    }
    [[nodiscard]] std::size_t experts() const noexcept { return experts_; }
    [[nodiscard]] std::size_t width() const noexcept { return k_; }
    [[nodiscard]] std::size_t window_first() const noexcept { return first_; }
    [[nodiscard]] std::size_t window_count() const noexcept { return raw_.size(); }
    // Rows routed to `expert` inside the current window; 0 for an expert outside it.
    [[nodiscard]] std::uint64_t rows(std::size_t expert) const {
        if (expert >= experts_) throw std::out_of_range("rot-lut calib: expert");
        return in_window(expert) ? count_[expert - first_] : 0U;
    }
    [[nodiscard]] std::uint64_t pooled_rows() const noexcept { return pooled_rows_; }
    [[nodiscard]] bool pooled_sealed() const noexcept { return sealed_; }

    // Moves the window: frees every raw matrix, zeroes the row counts and seals the pooled moments (the first window
    // sees the whole row stream once; replays for later windows must not count the pool again).
    void set_window(std::size_t first, std::size_t count) {
        if (count == 0U || first > experts_ || count > experts_ - first) throw std::invalid_argument("rot-lut calib: expert window");
        if (!raw_.empty()) sealed_ = true;
        first_ = first;
        raw_.assign(count, {});
        count_.assign(count, 0U);
        released_.assign(count, 0U);
    }
    // One input row of the bank, whoever it was routed to (the pool every expert borrows from). Ignored once sealed.
    void add_pooled(const float* x) {
        if (sealed_) return;
        accumulate_weighted_packed(x, k_, 1.0, pooled_);
        ++pooled_rows_;
    }
    // One row routed to `expert` with router weight `gate`: gate^2 x x^T. An expert outside the window gets nothing: no
    // count, no storage. An expert index beyond the bank throws.
    void add_routed(std::size_t expert, double gate, const float* x) {
        if (expert >= experts_) throw std::out_of_range("rot-lut calib: expert");
        if (!in_window(expert)) return;
        const std::size_t slot = expert - first_;
        if (released_[slot]) throw std::logic_error("rot-lut calib: expert already released");
        accumulate_weighted_packed(x, k_, gate * gate, raw_[slot]);
        ++count_[slot];
    }
    // Frees the raw moments of a coded expert; shrunk(expert) throws afterwards.
    void release(std::size_t expert) {
        require_window(expert);
        std::vector<double>().swap(raw_[expert - first_]);
        released_[expert - first_] = 1U;
    }
    // Shrunk, damped moments of one expert in the window: full, symmetric, unit mean diagonal before the damp term.
    [[nodiscard]] std::vector<double> shrunk(std::size_t expert, double tau, double damp = kDefaultDamp) const {
        require_window(expert);
        if (released_[expert - first_]) throw std::logic_error("rot-lut calib: expert already released");
        if (pooled_rows_ == 0U) throw std::runtime_error("rot-lut calib: routed bank without pooled rows");
        if (!(tau >= 0.0) || !(damp >= 0.0)) throw std::invalid_argument("rot-lut calib: tau and damp must be >= 0");
        const auto mean_diagonal = [this](const std::vector<double>& h) {
            double sum = 0.0;
            for (std::size_t i = 0; i < k_; ++i) sum += h[detail::tri(i) + i];
            return sum / static_cast<double>(k_);
        };
        const double pool_mean = mean_diagonal(pooled_);
        if (!(pool_mean > 0.0)) throw std::runtime_error("rot-lut calib: routed bank pooled moments are zero");
        const auto& raw = raw_[expert - first_];
        const double raw_mean = raw.empty() ? 0.0 : mean_diagonal(raw);
        const double n = raw_mean > 0.0 ? static_cast<double>(count_[expert - first_]) : 0.0;
        const double own = n + tau > 0.0 ? n / (n + tau) : 0.0;
        const double a = raw_mean > 0.0 ? own / raw_mean : 0.0, b = (1.0 - own) / pool_mean;
        std::vector<double> h(k_ * k_);
        for (std::size_t i = 0; i < k_; ++i) {
            const std::size_t at = detail::tri(i);
            for (std::size_t j = 0; j <= i; ++j) {
                const double v = (a != 0.0 ? a * raw[at + j] : 0.0) + b * pooled_[at + j];
                h[i * k_ + j] = h[j * k_ + i] = v;
            }
        }
        for (std::size_t i = 0; i < k_; ++i) h[i * k_ + i] += damp;
        return h;
    }

private:
    [[nodiscard]] bool in_window(std::size_t expert) const noexcept { return expert >= first_ && expert - first_ < raw_.size(); }
    void require_window(std::size_t expert) const {
        if (!in_window(expert)) throw std::out_of_range("rot-lut calib: expert outside the window");
    }

    std::size_t k_, experts_, first_ = 0;
    std::vector<std::vector<double>> raw_;  // packed lower triangles of the window, empty until a row arrives
    std::vector<std::uint64_t> count_;
    std::vector<std::uint8_t> released_;
    std::vector<double> pooled_;  // packed
    std::uint64_t pooled_rows_ = 0;
    bool sealed_ = false;
};

// Memory plan of a windowed bank calibration, in bytes of the matrices it holds: the pooled moments, `window` raw
// matrices (all packed), the full k x k matrix shrunk() returns, one widened input row, and the working set of the
// consumer's verified_inverse_factor on that matrix (inverse_factor_bytes with `threads`, the matrix passed on by move).
// The coder that runs on the factor afterwards is the caller's to budget. The all-at-once layout of the previous
// version held `experts` full matrices plus a full pooled one: 256 experts at K = 2048 is 8.6 GB.
struct BankWindowPlan {
    std::size_t window = 0;        // experts per pass; 0 when the budget cannot hold the pool and one expert
    std::size_t passes = 0;        // ceil(experts / window)
    std::uint64_t peak_bytes = 0;  // accounted peak for that window
};
constexpr std::uint64_t packed_moment_bytes(std::size_t k) noexcept {
    return static_cast<std::uint64_t>(k) * (static_cast<std::uint64_t>(k) + 1U) / 2U * sizeof(double);
}
constexpr std::uint64_t whole_bank_bytes(std::size_t experts, std::size_t k) noexcept {
    return (static_cast<std::uint64_t>(experts) + 1U) * static_cast<std::uint64_t>(k) * k * sizeof(double);
}
// Bytes held besides the window: pooled moments, the full matrix shrunk() returns, one widened row, the inverse factor.
constexpr std::uint64_t bank_fixed_bytes(std::size_t k, unsigned threads = 1U) noexcept {
    return packed_moment_bytes(k) + static_cast<std::uint64_t>(k) * k * sizeof(double) + k * sizeof(double) +
           inverse_factor_bytes(k, threads);
}
// Smallest budget that holds the pool and one expert.
constexpr std::uint64_t min_bank_budget(std::size_t k, unsigned threads = 1U) noexcept {
    return bank_fixed_bytes(k, threads) + packed_moment_bytes(k);
}
constexpr BankWindowPlan plan_bank_window(std::size_t experts, std::size_t k, std::uint64_t budget_bytes, unsigned threads = 1U) noexcept {
    const std::uint64_t packed = packed_moment_bytes(k), fixed = bank_fixed_bytes(k, threads);
    if (experts == 0U || k == 0U || budget_bytes < min_bank_budget(k, threads)) return {};
    const std::uint64_t fit = (budget_bytes - fixed) / packed;
    const std::size_t window = fit >= experts ? experts : static_cast<std::size_t>(fit);
    return {window, (experts + window - 1U) / window, fixed + window * packed};
}

// What stream_routed_bank did: passes over the row stream, experts per pass, accounted peak bytes (plan_bank_window),
// and the rows and checksum of the stream every pass replayed (BankRowSink).
struct BankStreamStats {
    std::size_t passes = 0, window = 0;
    std::uint64_t peak_bytes = 0;
    std::uint64_t replay_rows = 0, replay_checksum = 0;
};

// Receives the calibration rows of one pass, and keeps their count and a checksum of the whole stream (kind, expert,
// gate and row bits, in order) so a replay that differs from the first pass is seen instead of mixing two streams.
class BankRowSink {
public:
    explicit BankRowSink(RoutedConeMoments& bank) noexcept : bank_(bank) {}
    void pooled(const float* x) {
        mix(0U);
        mix_row(x);
        ++rows_;
        bank_.add_pooled(x);
    }
    void routed(std::size_t expert, double gate, const float* x) {
        mix(1U);
        mix(static_cast<std::uint64_t>(expert));
        std::uint64_t g = 0;
        std::memcpy(&g, &gate, sizeof g);
        mix(g);
        mix_row(x);
        ++rows_;
        bank_.add_routed(expert, gate, x);
    }
    [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }  // pooled and routed calls of this pass
    [[nodiscard]] std::uint64_t checksum() const noexcept { return hash_; }

private:
    void mix(std::uint64_t word) noexcept { hash_ = (hash_ ^ word) * 0x100000001b3ULL; }  // FNV-1a over 64-bit words
    void mix_row(const float* x) noexcept {
        for (std::size_t j = 0; j < bank_.width(); ++j) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, x + j, sizeof bits);
            mix(bits);
        }
    }

    RoutedConeMoments& bank_;
    std::uint64_t rows_ = 0, hash_ = 0xcbf29ce484222325ULL;
};

// Calibrates a routed bank in bounded memory. replay(sink) pushes the whole calibration row stream (sink.pooled(x),
// sink.routed(expert, gate, x)) in the same order every time it is called; it is called once per window, ceil(experts /
// window) times. consume(expert, std::vector<double>&& shrunk) is called once per expert in ascending order with the
// matrix RoutedConeMoments::shrunk returns, which is bit-identical to the all-at-once object's; the budget reserves the
// working set of verified_inverse_factor on it with factor_threads threads. Throws when the budget cannot hold the pool
// and one expert, and when a replay differs from the first pass in row count or checksum (before consuming any expert
// of that pass).
template <class Replay, class Consume>
inline BankStreamStats stream_routed_bank(std::size_t experts, std::size_t k, std::uint64_t budget_bytes, Replay&& replay,
                                          Consume&& consume, double tau, double damp = kDefaultDamp, unsigned factor_threads = 1U) {
    if (experts == 0U || k == 0U) throw std::invalid_argument("rot-lut calib: empty routed bank");
    const BankWindowPlan plan = plan_bank_window(experts, k, budget_bytes, factor_threads);
    if (plan.window == 0U)
        throw std::invalid_argument("rot-lut calib: budget of " + std::to_string(budget_bytes) +
                                    " bytes cannot hold the pooled moments, one expert and its inverse factor (" +
                                    std::to_string(min_bank_budget(k, factor_threads)) + " needed)");
    RoutedConeMoments bank(experts, k, 0U, plan.window);
    std::uint64_t rows = 0, checksum = 0;
    for (std::size_t first = 0; first < experts; first += plan.window) {
        const std::size_t count = std::min(plan.window, experts - first);
        if (first != 0U) bank.set_window(first, count);
        BankRowSink sink(bank);
        replay(sink);
        if (first == 0U) {
            rows = sink.rows();
            checksum = sink.checksum();
        } else if (sink.rows() != rows || sink.checksum() != checksum) {
            throw std::runtime_error("rot-lut calib: the replay for experts from " + std::to_string(first) + " pushed " +
                                     std::to_string(sink.rows()) + " rows (checksum differs: " +
                                     (sink.checksum() != checksum ? "yes" : "no") + ") against " + std::to_string(rows) +
                                     " in the first pass; replay must repeat the same stream");
        }
        for (std::size_t e = first; e < first + count; ++e) {
            consume(e, bank.shrunk(e, tau, damp));
            bank.release(e);
        }
    }
    return {plan.passes, plan.window, plan.peak_bytes, rows, checksum};
}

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
    // y += a * H[i] (a row of the symmetric moments), element-wise.
    void axpy_row(double a, std::size_t i, std::vector<double>& y) const noexcept {
        if (factor_) {
            axpy(a, factor_->h.data() + i * k_, y.data(), k_);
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
            axpy(-err, ui + i + 1U, work_.data() + i + 1U, k_ - i - 1U);  // y - e x is y + (-e) x in IEEE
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
        // Sequential, as std::inner_product, but under this header's contraction setting.
        double energy = 0.0;
        for (std::size_t j = 0; j < k_; ++j) energy += error_[j] * g_[j];
        energy_ = energy;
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
        axpy(n - s, ha_.data(), g_.data(), k_);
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
            axpy(step, ha_.data(), g_.data(), k_);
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

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

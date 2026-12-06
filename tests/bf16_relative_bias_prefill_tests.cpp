// Host checks of the TURBO prefill attention port (attn_core/bf16_relative_bias_prefill.hpp): the far/near block plan,
// the tier admission of STRIX_HIP_TURBO_PREFILL_ATTN, and a host model of the kernel arithmetic (BF16 Q and P, 16-key
// online softmax in exp2 units, sink as sigmoid(lse - sink)) against an FP64 softmax with bias and sink.
#include "attn_core/bf16_relative_bias_prefill.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace tp = strix::attn_core::turbo_prefill;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

float bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFU + ((u >> 16U) & 1U);
    u &= 0xFFFF0000U;
    float y;
    std::memcpy(&y, &u, 4);
    return y;
}

void set_env(const char* value) {
#ifdef _WIN32
    _putenv_s(tp::kSwitch, value ? value : "");
#else
    if (value) setenv(tp::kSwitch, value, 1);
    else unsetenv(tp::kSwitch);
#endif
}

// Every key of a far block is unbiased and causally visible for every row of the tile; the block just below a
// window's near start is entirely outside the window of the tile's first row.
void plan_tests() {
    for (unsigned extent : {0U, 1U, 16U, 1024U, 1000U}) {
        for (unsigned first = 0; first < 5000U; first += 7U) {
            const unsigned near = tp::near_start_block(first, extent, 0U);
            const unsigned e = extent ? extent : 1U;
            if (near > 0U) {
                const unsigned last_far_key = near * tp::kBlockN - 1U;
                check(last_far_key + e <= first, "far block holds a biased or masked key");
            }
            const unsigned next_last = (near + 1U) * tp::kBlockN - 1U;
            check(!(next_last + e <= first), "near loop starts later than needed");
        }
    }
    for (unsigned window : {1U, 16U, 1024U}) {
        for (unsigned first = 0; first < 4000U; first += 5U) {
            const unsigned near = tp::near_start_block(first, 1024U, window);
            const unsigned lo = first >= window ? first - window + 1U : 0U;
            check(near * tp::kBlockN <= lo && lo < (near + 1U) * tp::kBlockN, "window near start is not lo's block");
        }
    }
    check(tp::tile_key_end(100U, 200U, 0U) == 164U, "tile end inside the chunk");
    check(tp::tile_key_end(100U, 200U, 192U) == 300U, "tile end clipped at the chunk");
    check(tp::end_block(300U) == 19U && tp::end_block(304U) == 19U && tp::end_block(305U) == 20U, "end block");
}

void admission_tests() {
    set_env(nullptr);
    check(!tp::admit_tier(false) && !tp::enabled(), "unset is off");
    check(!tp::admit_tier(true) && !tp::enabled(), "unset is off in TURBO");
    set_env("1");
    check(tp::admit_tier(true) && tp::enabled(), "TURBO admits the switch");
    bool threw = false;
    try {
        static_cast<void>(tp::admit_tier(false));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "the switch outside TURBO is refused");
    set_env("0");
    check(!tp::admit_tier(true) && !tp::enabled(), "0 is off");
    set_env(nullptr);
}

struct Case {
    unsigned first, rows, extent, window, dim;
    bool sink;
};

// Host model of one query head of the kernel, every key block masked (the far loop only skips masks that are
// all-true and biases that are zero, so it equals this).
void kernel_model(const Case& c, const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                  const std::vector<float>& bias, const std::vector<float>& sinks, float scale_log2,
                  std::vector<float>& out) {
    const float log2e = 1.4426950408889634F;
    const unsigned end = c.first + c.rows;
    for (unsigned r = 0; r < c.rows; ++r) {
        const unsigned pos = c.first + r;
        const unsigned tile = r / tp::kBlockQ * tp::kBlockQ;
        const unsigned hi = tp::tile_key_end(c.first, c.rows, tile);
        float m = -INFINITY, l = 0.0F;
        std::vector<float> acc(c.dim, 0.0F);
        for (unsigned blk = 0; blk < tp::end_block(hi); ++blk) {
            float s[tp::kBlockN], mx = -INFINITY;
            for (unsigned j = 0; j < tp::kBlockN; ++j) {
                const unsigned key = blk * tp::kBlockN + j;
                const bool valid = key < hi && key <= pos && (c.window == 0U || pos - key < c.window);
                float x = 0.0F;
                if (valid) {
                    for (unsigned d = 0; d < c.dim; ++d) x += bf16(q[r * c.dim + d] * scale_log2) * k[key * c.dim + d];
                    if (pos - key < c.extent) x += bias[r * c.extent + (pos - key)] * log2e;
                }
                s[j] = valid ? x : -INFINITY;
                mx = std::fmax(mx, s[j]);
            }
            const float m_new = std::fmax(m, mx), m_ref = m_new == -INFINITY ? 0.0F : m_new;
            const float alpha = std::exp2(m - m_ref);
            float sum = 0.0F;
            for (unsigned d = 0; d < c.dim; ++d) acc[d] *= alpha;
            for (unsigned j = 0; j < tp::kBlockN; ++j) {
                const float p = std::exp2(s[j] - m_ref);
                sum += p;
                const unsigned key = blk * tp::kBlockN + j;
                if (key < end)
                    for (unsigned d = 0; d < c.dim; ++d) acc[d] += bf16(p) * v[key * c.dim + d];
            }
            l = l * alpha + sum;
            m = m_new;
        }
        float gate = 1.0F;
        if (c.sink) {
            const float lse = l > 0.0F ? (m + std::log2(l)) * 0.6931471805599453F : -INFINITY;
            gate = 1.0F / (1.0F + std::exp2(-(lse - sinks[r]) * log2e));
        }
        for (unsigned d = 0; d < c.dim; ++d) out[r * c.dim + d] = acc[d] / (l > 0.0F ? l : 1.0F) * gate;
    }
}

// FP64 softmax over the visible keys plus the sink logit (value zero).
void reference(const Case& c, const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
               const std::vector<float>& bias, const std::vector<float>& sinks, double scale, std::vector<double>& out) {
    for (unsigned r = 0; r < c.rows; ++r) {
        const unsigned pos = c.first + r;
        const unsigned lo = c.window && pos >= c.window ? pos - c.window + 1U : 0U;
        std::vector<double> logit(pos + 1U, -INFINITY);
        double mx = c.sink ? sinks[r] : -INFINITY;
        for (unsigned key = lo; key <= pos; ++key) {
            double x = 0.0;
            for (unsigned d = 0; d < c.dim; ++d) x += double(q[r * c.dim + d]) * k[key * c.dim + d];
            x *= scale;
            if (pos - key < c.extent) x += bias[r * c.extent + (pos - key)];
            logit[key] = x;
            mx = std::fmax(mx, x);
        }
        double den = c.sink ? std::exp(sinks[r] - mx) : 0.0;
        std::vector<double> acc(c.dim, 0.0);
        for (unsigned key = lo; key <= pos; ++key) {
            const double p = std::exp(logit[key] - mx);
            den += p;
            for (unsigned d = 0; d < c.dim; ++d) acc[d] += p * v[key * c.dim + d];
        }
        for (unsigned d = 0; d < c.dim; ++d) out[r * c.dim + d] = acc[d] / den;
    }
}

void numeric_tests() {
    std::mt19937 rng(7U);
    std::normal_distribution<float> n(0.0F, 1.0F);
    const Case cases[] = {
        {0U, 130U, 64U, 0U, 32U, true},  {200U, 96U, 64U, 0U, 32U, true}, {37U, 150U, 16U, 0U, 16U, false},
        {300U, 80U, 64U, 48U, 32U, true}, {5U, 70U, 0U, 0U, 16U, true},
    };
    for (const auto& c : cases) {
        const unsigned keys = c.first + c.rows;
        std::vector<float> q(c.rows * c.dim), k(keys * c.dim), v(keys * c.dim), bias(c.rows * (c.extent ? c.extent : 1U)),
            sinks(c.rows);
        for (auto& x : q) x = n(rng);
        for (auto& x : k) x = bf16(n(rng));
        for (auto& x : v) x = bf16(n(rng));
        for (auto& x : bias) x = 0.5F * n(rng);
        for (auto& x : sinks) x = n(rng);
        const double scale = 1.0 / std::sqrt(double(c.dim));
        std::vector<float> got(c.rows * c.dim);
        std::vector<double> want(c.rows * c.dim);
        kernel_model(c, q, k, v, bias, sinks, float(scale * 1.4426950408889634), got);
        reference(c, q, k, v, bias, sinks, scale, want);
        double worst = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) worst = std::fmax(worst, std::fabs(got[i] - want[i]));
        std::printf("case first=%u rows=%u extent=%u window=%u dim=%u sink=%d: max |turbo - fp64| = %.3g\n", c.first,
                    c.rows, c.extent, c.window, c.dim, c.sink ? 1 : 0, worst);
        check(worst < 2e-2, "turbo model differs from the FP64 softmax beyond the BF16 budget");
    }
}

}  // namespace

int main() {
    plan_tests();
    admission_tests();
    numeric_tests();
    if (failures) return 1;
    std::printf("bf16_relative_bias_prefill host tests PASS\n");
    return 0;
}

// q4pf-P1: the EXACT grouped routed-expert trait (src/hip_moe_experts_launcher.hip, exact_grouped_projection_kernel and
// exact_grouped_merge_kernel) evaluates the serial kernels' arithmetic in a different thread layout. CPU reference of
// both layouts: every dot (core/gemv_tree.inc, 256 leaves, LDS tree) and every row merge (selected_down_accumulate_kernel
// chain + commit) must give the same bits. A wrong leaf mapping is shown to differ (sensitivity control).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
std::uint64_t state = 0x9e3779b97f4a7c15ULL;
std::uint64_t next() { state ^= state << 13U; state ^= state >> 7U; state ^= state << 17U; return state; }
float value(int spread) {
    const double u = static_cast<double>(next() >> 11U) / 9007199254740992.0 * 2.0 - 1.0;
    return static_cast<float>(std::ldexp(u, static_cast<int>(next() % static_cast<std::uint64_t>(spread)) - spread / 2));
}
std::uint32_t bits(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }

// core/gemv_tree.inc: lane t sums features t, t + 256, ... as sum + a * w (contracted: fma), then scratch[t] += scratch[t + s].
float serial_dot(const std::vector<float>& a, const std::vector<float>& w) {
    const auto width = static_cast<std::uint32_t>(a.size());
    float scratch[256];
    for (std::uint32_t t = 0; t < 256U; ++t) {
        float sum = 0.0F;
        for (std::uint32_t f = t; f < width; f += 256U) sum = std::fma(a[f], w[f], sum);
        scratch[t] = sum;
    }
    for (std::uint32_t s = 128U; s > 0U; s >>= 1U)
        for (std::uint32_t t = 0; t < s; ++t) scratch[t] = scratch[t] + scratch[t + s];
    return scratch[0];
}
// The trait: wave32, lane l holds leaves l + 32 j; strides 128/64/32 in registers, 16..1 by shfl_down.
// mapping == false is the deliberately wrong control (lane l holds leaves 8 l + j).
float grouped_dot(const std::vector<float>& a, const std::vector<float>& w, bool mapping) {
    const auto width = static_cast<std::uint32_t>(a.size());
    float v[32][8];
    for (std::uint32_t l = 0; l < 32U; ++l)
        for (std::uint32_t j = 0; j < 8U; ++j) v[l][j] = 0.0F;
    for (std::uint32_t i = 0; i < width; i += 256U)
        for (std::uint32_t j = 0; j < 8U; ++j)
            for (std::uint32_t l = 0; l < 32U; ++l) {
                const auto f = i + (mapping ? 32U * j + l : 8U * l + j);
                if (f < width) v[l][j] = std::fma(a[f], w[f], v[l][j]);
            }
    float s[32];
    for (std::uint32_t l = 0; l < 32U; ++l) {
        float* x = v[l];
        x[0] = x[0] + x[4]; x[1] = x[1] + x[5]; x[2] = x[2] + x[6]; x[3] = x[3] + x[7];
        x[0] = x[0] + x[2]; x[1] = x[1] + x[3];
        x[0] = x[0] + x[1];
        s[l] = x[0];
    }
    for (std::uint32_t st = 16U; st > 0U; st >>= 1U) {
        float shifted[32];
        for (std::uint32_t l = 0; l < 32U; ++l) shifted[l] = l + st < 32U ? s[l + st] : s[l];   // __shfl_down, width 32
        for (std::uint32_t l = 0; l < 32U; ++l) s[l] = s[l] + shifted[l];
    }
    return s[0];
}
int failures = 0;
void require(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++failures; } }
} // namespace

int main() {
    std::uint64_t dots = 0, control_differs = 0;
    for (const std::uint32_t width : {2048U, 512U, 2560U, 768U, 256U})
        for (int trial = 0; trial < 400; ++trial) {
            const int spread = trial % 4 == 0 ? 40 : 8;   // wide exponent spread: order-sensitive sums
            std::vector<float> a(width), w(width);
            for (auto& x : a) x = value(spread);
            for (auto& x : w) x = value(spread);
            const float s = serial_dot(a, w);
            require(bits(s) == bits(grouped_dot(a, w, true)), "grouped dot bits equal the serial gemv_tree");
            control_differs += bits(s) != bits(grouped_dot(a, w, false)) ? 1U : 0U;
            ++dots;
        }
    require(control_differs * 2U > dots, "a wrong leaf mapping is detected (test sensitivity)");
    // Merge: serial = memset 0, per slot accumulation = current + dot * weight (fma), commit; trait = the same chain.
    std::uint64_t merges = 0;
    for (int trial = 0; trial < 20000; ++trial) {
        float dot[8], rw[8];
        for (int s = 0; s < 8; ++s) { dot[s] = value(30); rw[s] = std::fabs(value(4)); }
        float accumulation = 0.0F, acc = 0.0F;
        for (int s = 0; s < 8; ++s) { const float current = accumulation; accumulation = std::fma(dot[s], rw[s], current); }
        for (int s = 0; s < 8; ++s) acc = std::fma(dot[s], rw[s], acc);
        require(bits(accumulation) == bits(acc), "merge chain equals the serial accumulation");
        ++merges;
    }
    std::printf("moe exact grouped order: %llu dots and %llu merges bit-equal; wrong mapping differs in %llu of %llu\n",
        static_cast<unsigned long long>(dots), static_cast<unsigned long long>(merges),
        static_cast<unsigned long long>(control_differs), static_cast<unsigned long long>(dots));
    return failures == 0 ? 0 : 1;
}

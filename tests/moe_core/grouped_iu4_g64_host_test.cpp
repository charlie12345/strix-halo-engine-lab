// Integer W4A4 g64 grouped expert class (src/moe_core/grouped_iu4_g64.hpp): the host arithmetic the loader and the
// device body share, against independent references written here (a naive Hadamard matrix, a per-element quantiser,
// an exact integer / double product), plus the product-preservation and outlier properties of the h32 variant, the
// image layout, the manifest admission and the numerical identity of the two variants.
#include "moe_core/expert_gemm_select.hpp"
#include "moe_core/grouped_iu4_g64.hpp"
#include "strix/decode_numerical_profile.hpp"
#include "strix/moe_w4a4_images.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
namespace i4 = strix::moe_core::grouped_iu4_g64;
using i4::Activation;
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what);
}

// Independent round-to-nearest-even of a finite float.
int rne(float v) {
    const double f = std::floor(static_cast<double>(v)), d = static_cast<double>(v) - f;
    const long long lo = static_cast<long long>(f);
    return static_cast<int>(lo + ((d > 0.5 || (d == 0.5 && (lo & 1LL) != 0)) ? 1 : 0));
}

struct Matrix {
    unsigned k, n;
    std::vector<float> w;  // [n][k]
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales;
    Matrix(unsigned k_, unsigned n_, std::mt19937& rng, Activation a) : k(k_), n(n_), w(std::size_t{k_} * n_) {
        std::normal_distribution<float> dist(0.0F, 0.05F);
        for (auto& v : w) v = dist(rng);
        codes.assign(i4::code_bytes(k, n), 0xa5);
        scales.assign(i4::scale_count(k, n), 0);
        i4::build_matrix([&](unsigned c, float* out) { for (unsigned i = 0; i < k; ++i) out[i] = w[std::size_t{c} * k + i]; },
                         k, n, a, codes.data(), scales.data());
    }
};

double exact_dot(const float* x, const float* w, unsigned k) {
    double s = 0.0;
    for (unsigned i = 0; i < k; ++i) s += static_cast<double>(x[i]) * static_cast<double>(w[i]);
    return s;
}

void test_hadamard(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0F, 1.0F);
    float x[128], y[128];
    for (unsigned i = 0; i < 128U; ++i) y[i] = x[i] = dist(rng);
    i4::hadamard128(y);
    double worst = 0.0, energy_in = 0.0, energy_out = 0.0;
    for (unsigned i = 0; i < 128U; ++i) {
        double naive = 0.0;
        for (unsigned j = 0; j < 128U; ++j) naive += (std::popcount(i & j) & 1 ? -1.0 : 1.0) * static_cast<double>(x[j]);
        naive /= std::sqrt(128.0);
        worst = std::fmax(worst, std::fabs(naive - static_cast<double>(y[i])));
        energy_in += static_cast<double>(x[i]) * x[i];
        energy_out += static_cast<double>(y[i]) * y[i];
    }
    check(worst < 2e-5, "hadamard128 equals the natural-order Walsh-Hadamard matrix / sqrt(128)");
    check(std::fabs(energy_in - energy_out) < 1e-4 * energy_in, "hadamard128 is orthonormal");
    i4::hadamard128(y);
    worst = 0.0;
    for (unsigned i = 0; i < 128U; ++i) worst = std::fmax(worst, std::fabs(static_cast<double>(y[i]) - x[i]));
    check(worst < 2e-5, "hadamard128 is its own inverse");
}

void test_activation_quantiser(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0F, 3.0F);
    constexpr unsigned width = 512U;
    std::vector<float> x(width);
    for (auto& v : x) v = dist(rng);
    for (unsigned i = 128U; i < 192U; ++i) x[i] = 0.0F;  // an all-zero group: scale 1, codes 0
    x[300] = 1e-30F;
    std::vector<std::int8_t> q(width);
    std::vector<float> s(width / 64U);
    i4::quantise_row(x.data(), width, Activation::plain, q.data(), s.data());
    bool same = true;
    for (unsigned g = 0; g < width / 64U; ++g) {
        float amax = 0.0F;
        for (unsigned i = 0; i < 64U; ++i) amax = std::fabs(x[g * 64U + i]) > amax ? std::fabs(x[g * 64U + i]) : amax;
        const float scale = amax == 0.0F ? 1.0F : amax / 7.0F;
        same = same && s[g] == scale;
        for (unsigned i = 0; i < 64U; ++i) {
            int r = rne(x[g * 64U + i] / scale);
            r = r < -7 ? -7 : r > 7 ? 7 : r;
            same = same && q[g * 64U + i] == r;
        }
    }
    check(same, "plain activation quantiser: per-row K64 scale max/7, RNE codes in [-7, 7]");
    check(s[2] == 1.0F && q[128] == 0 && q[191] == 0, "all-zero group keeps scale 1");
    // h32 = the same quantiser on the rotated blocks.
    std::vector<float> rotated = x;
    for (unsigned b = 0; b < width / 128U; ++b) i4::hadamard128(rotated.data() + b * 128U);
    std::vector<std::int8_t> q_h(width), q_r(width);
    std::vector<float> s_h(width / 64U), s_r(width / 64U);
    i4::quantise_row(x.data(), width, Activation::h32, q_h.data(), s_h.data());
    i4::quantise_row(rotated.data(), width, Activation::plain, q_r.data(), s_r.data());
    check(q_h == q_r && s_h == s_r, "h32 activation quantiser = plain quantiser of the rotated blocks");
}

void test_weight_image(std::mt19937& rng) {
    const Matrix m(256U, 48U, rng, Activation::plain);
    bool range = true, error = true, layout = true;
    for (unsigned c = 0; c < m.n; ++c)
        for (unsigned g = 0; g < m.k / 64U; ++g) {
            const float s = strix::core::onfly::f16_bits_to_f32(m.scales[std::size_t{c} * (m.k / 64U) + g]);
            float pos = 0.0F, neg = 0.0F;
            for (unsigned i = 0; i < 64U; ++i) {
                const float w = m.w[std::size_t{c} * m.k + g * 64U + i];
                pos = w > pos ? w : pos;
                neg = -w > neg ? -w : neg;
            }
            for (unsigned i = 0; i < 64U; ++i) {
                const unsigned k = g * 64U + i;
                const int code = i4::weight_code(m.codes.data(), k, c, m.n);
                const float w = m.w[std::size_t{c} * m.k + k];
                range = range && code >= -8 && code <= 7;
                // Independent placement: tile [k / 16][c / 16], column c % 16, byte (k % 16) / 2, low nibble = even k.
                const std::size_t at = ((std::size_t{k / 16U} * (m.n / 16U) + c / 16U) * 16U + c % 16U) * 8U + (k % 16U) / 2U;
                const int nibble = (m.codes[at] >> (4U * (k & 1U))) & 15;
                layout = layout && (nibble < 8 ? nibble : nibble - 16) == code;
                // Fast full range rule: an unclipped value is within half a step; the rule clips at most 10 % of range.
                const float back = s * static_cast<float>(code);
                if (w < 7.0F * s && w > -8.0F * s) error = error && std::fabs(w - back) <= 0.5001F * s;
            }
            range = range && s > 0.0F && s <= 1.01F * 0.9F * std::fmax(pos / 7.0F, neg / 8.0F) + 1e-12F;
        }
    check(range, "weight codes in [-8, 7], scale = 0.9 x the full-range step (FP16)");
    check(layout, "weight image is the core/iu4.hpp K16 x N16 tile order");
    check(error, "unclipped weights requantise within half a step");
}

// Exact-arithmetic case: power-of-two scales make every flush exact, so the reference must equal the integer result.
void test_int_reference_exact() {
    constexpr unsigned k = 128U, n = 16U;
    std::vector<std::int8_t> aq(k);
    std::vector<float> as{0.25F, 2.0F};
    std::vector<std::uint8_t> codes(i4::code_bytes(k, n), 0);
    std::vector<std::uint16_t> scales(i4::scale_count(k, n));
    long long expect[2] = {0, 0};
    for (unsigned i = 0; i < k; ++i) {
        aq[i] = static_cast<std::int8_t>(static_cast<int>((i * 5U) % 15U) - 7);
        const int w = static_cast<int>((i * 3U + 1U) % 16U) - 8;
        std::uint8_t& byte = codes[strix::core::iu4_weight_byte(static_cast<int>(i), 3, static_cast<int>(n))];
        byte = static_cast<std::uint8_t>(byte | ((static_cast<unsigned>(w) & 15U) << (4U * (i & 1U))));
        expect[i / 64U] += static_cast<long long>(aq[i]) * w;
    }
    for (auto& v : scales) v = strix::core::onfly::f32_to_f16_bits(0.5F);
    scales[3U * 2U + 1U] = strix::core::onfly::f32_to_f16_bits(0.125F);
    const float got = i4::dot(aq.data(), as.data(), codes.data(), scales.data(), k, n, 3U);
    const double want = static_cast<double>(expect[0]) * 0.25 * 0.5 + static_cast<double>(expect[1]) * 2.0 * 0.125;
    check(static_cast<double>(got) == want, "integer reference: exact int32 group sums, ascending flush");
    check(i4::dot(aq.data(), as.data(), codes.data(), scales.data(), k, n, 4U) == 0.0F, "integer reference: zero column");
}

struct Errors { double h32 = 0.0, plain = 0.0, signal = 0.0; };
// Relative RMS error of the W4A4 product against the FP32 product, both variants on the same rows and weights.
Errors product_errors(std::mt19937& rng, bool outlier) {
    constexpr unsigned k = 512U, n = 64U, rows = 24U;
    std::mt19937 wr(rng());
    std::mt19937 wr2 = wr;
    const Matrix plain(k, n, wr, Activation::plain), h32(k, n, wr2, Activation::h32);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    Errors e;
    std::vector<float> x(k), s(k / 64U);
    std::vector<std::int8_t> q(k);
    for (unsigned r = 0; r < rows; ++r) {
        for (auto& v : x) v = dist(rng);
        if (outlier)
            for (unsigned b = 0; b < k / 128U; ++b) x[b * 128U + (r * 7U + b * 13U) % 128U] = (r & 1U) != 0U ? 60.0F : -60.0F;
        for (const auto* m : {&plain, &h32}) {
            const Activation a = m == &plain ? Activation::plain : Activation::h32;
            i4::quantise_row(x.data(), k, a, q.data(), s.data());
            for (unsigned c = 0; c < n; ++c) {
                const double want = exact_dot(x.data(), plain.w.data() + std::size_t{c} * k, k);
                const double got = i4::dot(q.data(), s.data(), m->codes.data(), m->scales.data(), k, n, c);
                (a == Activation::plain ? e.plain : e.h32) += (got - want) * (got - want);
                if (a == Activation::plain) e.signal += want * want;
            }
        }
    }
    e.h32 = std::sqrt(e.h32 / e.signal);
    e.plain = std::sqrt(e.plain / e.signal);
    return e;
}

void test_products(std::mt19937& rng) {
    // The rotation preserves the unquantised product.
    std::normal_distribution<float> dist(0.0F, 1.0F);
    float x[128], w[128];
    for (unsigned i = 0; i < 128U; ++i) { x[i] = dist(rng); w[i] = dist(rng); }
    const double before = exact_dot(x, w, 128U);
    i4::hadamard128(x);
    i4::hadamard128(w);
    check(std::fabs(exact_dot(x, w, 128U) - before) < 1e-4, "rotating both operands preserves the product");
    const Errors smooth = product_errors(rng, false), spiky = product_errors(rng, true);
    std::printf("W4A4 relative RMS error vs FP32: gaussian rows plain %.4f h32 %.4f; outlier rows plain %.4f h32 %.4f\n",
                smooth.plain, smooth.h32, spiky.plain, spiky.h32);
    check(smooth.plain < 0.25 && smooth.h32 < 0.25, "W4A4 product within the 4-bit noise budget on gaussian rows");
    check(spiky.h32 < 0.6 * spiky.plain, "h32 keeps rows with outliers accurate where plain loses the group");
}

void test_class_tables() {
    namespace g = strix::moe_core::expert_gemm;
    namespace lp = strix::lowprec;
    check(i4::supported(2048U, 512U) && i4::supported(2560U, 640U) && !i4::supported(2048U, 640U) && !i4::supported(4096U, 1536U),
          "class geometries");
    check(i4::code_bytes(2048U, 512U) == 524288U && i4::scale_count(2048U, 512U) == 16384U && i4::scale_count(512U, 2048U) == 16384U,
          "image sizes");
    // 4.25 bits per weight: 256 experts x 3 matrices of 2048 x 512.
    check(i4::layer_bytes(2048U, 512U, 256U) == 256ULL * 3ULL * (524288ULL + 32768ULL), "layer bytes");
    const auto w = i4::workspace(2064U, 2064U * 8U, 514U, 2048U, 512U);
    check(w.tiles == 0U && w.count % 256U == 0U && w.token_codes % 256U == 0U && w.down_codes % 256U == 0U && w.gate % 256U == 0U &&
              w.token_scales >= w.token_codes + 2064U * 1024U && w.down_scales >= w.down_codes + 2064U * 8U * 256U &&
              w.bytes >= w.gate + std::size_t{2064U} * 8U * 512U * 4U,
          "workspace parts are aligned and disjoint");
    check(i4::plan(16384U, 256U) == 2 && i4::plan(16383U, 256U) == 1 && i4::tile_rows(2) == 128U && i4::tile_rows(1) == 64U, "tile plan");
    // Selection: explicit, FAST / TURBO, prefill regime, RDNA integer WMMA only.
    const auto rdna35 = lp::capabilities(lp::Device::rdna35), sm120 = lp::capabilities(lp::Device::sm_120);
    for (const auto weights : {g::ExpertWeights::gguf_kquant, g::ExpertWeights::gguf_iq}) {
        check(g::select(weights, rdna35, 2048U, g::Tier::fast, g::Override::w4a4) == g::Body::grouped_iu4a4, "rdna35 w4a4 prefill");
        check(g::select(weights, rdna35, 2048U, g::Tier::turbo, g::Override::w4a4) == g::Body::grouped_iu4a4, "rdna35 w4a4 turbo");
        check(g::select(weights, rdna35, 2048U, g::Tier::fast) == g::Body::incumbent, "explicit only at FAST");
        check(g::select(weights, rdna35, 2048U, g::Tier::turbo) == g::Body::incumbent, "explicit only at TURBO");
        check(g::select(weights, rdna35, 2048U, g::Tier::exact, g::Override::w4a4) == g::Body::incumbent, "never EXACT");
        check(g::select(weights, rdna35, 64U, g::Tier::fast, g::Override::w4a4) == g::Body::incumbent, "prefill regime only");
        check(g::select(weights, rdna35, 2048U, g::Tier::fast, g::Override::incumbent) == g::Body::incumbent, "override incumbent");
        check(g::select(weights, sm120, 2048U, g::Tier::fast, g::Override::w4a4) == g::Body::incumbent, "no row off RDNA");
    }
    check(g::name(g::Body::grouped_iu4a4) == "grouped-iu4a4-g64-v1", "body name");
    check(i4::identity(Activation::h32) != i4::identity(Activation::plain), "one identity per variant");
    bool ok = false;
    check(g::parse_w4a4_activation("", ok) == Activation::h32 && ok, "default variant h32");
    check(g::parse_w4a4_activation("plain", ok) == Activation::plain && ok, "plain variant");
    (void)g::parse_w4a4_activation("h64", ok);
    check(!ok, "unknown variant refused");
}

void test_identity() {
    using namespace strix;
    const auto base = DecodeNumericalProfile::exact_v5;
    const NumericalProfilePair plain{base, base, 0U}, kq{base, base, kFastPrefillMoeKQuant},
        h{base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4H32}, p{base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4Plain};
    const auto id = [](NumericalProfilePair v) { return numerical_profile_pair_identity(v); };
    check(id(h) != id(kq) && id(p) != id(kq) && id(h) != id(p) && id(kq) != id(plain), "each W4A4 variant has its own pair identity");
    check(numerical_profile_pair_admitted(h) && numerical_profile_pair_admitted(p), "variant on the WMMA prompt MoE is admitted");
    check(!numerical_profile_pair_admitted({base, base, kFastPrefillMoeW4a4H32}), "W4A4 without the WMMA prompt MoE is refused");
    check(!numerical_profile_pair_admitted({base, base, kFastPrefillMoeKQuant | kFastPrefillMoeW4a4}), "both variants at once are refused");
}

void test_admission() {
    using namespace strix;
    ModelManifest manifest;
    const auto add = [&](const char* name, std::uint64_t k, std::uint64_t n, std::uint64_t experts, std::uint32_t type,
                         std::uint64_t block, std::uint64_t block_bytes) {
        ManifestTensor t;
        t.name = name;
        t.dimensions = {k, n, experts};
        t.ggml_type = type;
        t.byte_size = experts * n * (k / block) * block_bytes;
        manifest.tensors.push_back(t);
    };
    add("blk.0.ffn_gate_exps.weight", 2048U, 512U, 256U, 12U, 256U, 144U);
    add("blk.0.ffn_up_exps.weight", 2048U, 512U, 256U, 12U, 256U, 144U);
    add("blk.0.ffn_down_exps.weight", 512U, 2048U, 256U, 14U, 256U, 210U);
    add("blk.1.ffn_gate_exps.weight", 2048U, 512U, 256U, 12U, 256U, 144U);  // no partners: not admitted
    add("blk.2.ffn_gate_exps.weight", 4096U, 1536U, 128U, 12U, 256U, 144U);  // geometry outside the class
    add("blk.2.ffn_up_exps.weight", 4096U, 1536U, 128U, 12U, 256U, 144U);
    add("blk.2.ffn_down_exps.weight", 1536U, 4096U, 128U, 12U, 256U, 144U);
    const auto layers = moe_w4a4::admitted_layers(manifest);
    check(layers.size() == 1U && layers[0].gate == 0U && layers[0].up == 1U && layers[0].down == 2U && layers[0].hidden == 2048U &&
              layers[0].intermediate == 512U && layers[0].experts == 256U,
          "manifest admission: complete layers of the class only");
    check(moe_w4a4::image_bytes(manifest) == i4::layer_bytes(2048U, 512U, 256U) + 768U, "image bytes");
    manifest.tensors[2].byte_size -= 1U;
    check(moe_w4a4::admitted_layers(manifest).empty(), "a tensor whose size differs from its type and shape is refused");
}
}  // namespace

int main() {
    std::mt19937 rng(20261206U);
    test_hadamard(rng);
    test_activation_quantiser(rng);
    test_weight_image(rng);
    test_int_reference_exact();
    test_products(rng);
    test_class_tables();
    test_identity();
    test_admission();
    if (failures != 0) return 1;
    std::puts("grouped iu4 g64 host test: ok");
    return 0;
}

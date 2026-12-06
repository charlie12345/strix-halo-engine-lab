// Integer W4A4 g64 grouped expert body (src/moe_core/hip_grouped_iu4_g64.hpp) on the device against the CPU integer
// reference of its contract (src/moe_core/grouped_iu4_g64.hpp): every output bit of the full pass (token image, paired
// gate / up with the activation and down image in its epilogue, down), both activation variants, both tile plans, ragged
// tiles and an empty expert. The view's activation is a plain FP32 product so host and device agree bit for bit.
//   --timing [rows]  kernel-only rate of the pass at a prompt-chunk shape (256 experts, top 8): integer MAC rate of the
//                    two GEMM launches (TOPS = 2 x MAC / s) next to the launch times. No oracle in this mode.
// Exit 77 without a device that has integer 4-bit WMMA.
#include "moe_core/hip_grouped_iu4_g64.hpp"
#include "strix/hip_arch_caps.hpp"
#include "strix/lowprec/capability.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace i4 = strix::moe_core::grouped_iu4_g64;
using strix::core::IU4GroupTile;
constexpr unsigned H = 2048U, I = 512U;

void ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}
template <class T> T* device(std::size_t count) {
    void* p = nullptr;
    ok(hipMalloc(&p, std::max<std::size_t>(count, 1U) * sizeof(T)), "hipMalloc");
    return static_cast<T*>(p);
}
template <class T> T* upload(const std::vector<T>& v) {
    T* p = device<T>(v.size());
    ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return p;
}

struct View {
    const std::uint32_t* rows_of;
    const IU4GroupTile* tiles;
    unsigned ntiles;
    const float* x;
    float* out;
    unsigned* failed;
    __host__ __device__ __forceinline__ const std::uint32_t* token_rows() const { return rows_of; }
    __device__ __forceinline__ unsigned tile_count() const { return ntiles; }
    __device__ __forceinline__ IU4GroupTile tile(unsigned t) const { return tiles[t]; }
    __device__ __forceinline__ float input(unsigned r, unsigned k) const { return x[std::size_t{r} * H + k]; }
    __device__ __forceinline__ void fail_row(unsigned) const { atomicOr(failed, 1U); }
    __device__ __forceinline__ float activation(unsigned, float g, float u) const { return g * u; }
    __device__ __forceinline__ float* output(unsigned pos) const { return out + std::size_t{pos} * H; }
    __device__ __forceinline__ float round(float v) const { return v; }
    __device__ __forceinline__ void store_activation(unsigned, unsigned, const float (&)[4]) const {}
};

struct Plan {
    std::vector<std::uint32_t> rows_of;  // position -> prompt row
    std::vector<std::uint32_t> expert_of;
    std::vector<IU4GroupTile> tiles;
};
// counts[e] positions of expert e (expert order), rows drawn at random; tiles of at most `cap` rows.
Plan make_plan(const std::vector<unsigned>& counts, unsigned rows, unsigned cap, std::mt19937& rng) {
    Plan p;
    for (unsigned e = 0; e < counts.size(); ++e) {
        const unsigned first = static_cast<unsigned>(p.rows_of.size());
        for (unsigned i = 0; i < counts[e]; ++i) {
            p.rows_of.push_back(static_cast<std::uint32_t>(rng() % rows));
            p.expert_of.push_back(e);
        }
        for (unsigned at = 0; at < counts[e]; at += cap) p.tiles.push_back({e, first + at, std::min(cap, counts[e] - at)});
    }
    return p;
}

struct Images {
    std::vector<std::uint8_t> codes[3];
    std::vector<std::uint16_t> scales[3];
    i4::LayerImage device{};
};
Images make_images(unsigned experts, i4::Activation a, std::mt19937& rng, unsigned distinct) {
    Images im;
    std::normal_distribution<float> dist(0.0F, 0.02F);
    for (unsigned m = 0; m < 3U; ++m) {
        const unsigned k = m == 2U ? I : H, n = m == 2U ? H : I;
        const std::size_t cb = i4::code_bytes(k, n), sc = i4::scale_count(k, n);
        im.codes[m].assign(experts * cb, 0);
        im.scales[m].assign(experts * sc, 0);
        std::vector<float> w(std::size_t{k} * n);
        for (unsigned e = 0; e < experts; ++e) {
            if (e >= distinct) {  // timing: repeat the first images
                std::memcpy(im.codes[m].data() + e * cb, im.codes[m].data() + (e % distinct) * cb, cb);
                std::memcpy(im.scales[m].data() + e * sc, im.scales[m].data() + (e % distinct) * sc, sc * 2U);
                continue;
            }
            for (auto& v : w) v = dist(rng);
            i4::build_matrix([&](unsigned c, float* out) { std::memcpy(out, w.data() + std::size_t{c} * k, k * sizeof(float)); },
                             k, n, a, strix::lowprec::a4::WeightRule::mse_clip, im.codes[m].data() + e * cb, im.scales[m].data() + e * sc);
        }
        im.device.codes[m] = upload(im.codes[m]);
        im.device.scales[m] = upload(im.scales[m]);
    }
    im.device.experts = experts;
    im.device.hidden = H;
    im.device.intermediate = I;
    im.device.activation = a;
    im.device.down_a4 = true;
    return im;
}

template <bool Rotate> i4::hip::Status run(const View& v, const Images& im, unsigned rows, unsigned positions, unsigned max_tiles,
                                           int plan, std::uint8_t* ws) {
    return i4::hip::launch<H, I, Rotate, true>(v, im.device, rows, positions, max_tiles, plan, ws, nullptr, [] {});
}

int oracle(i4::Activation a, int plan, std::mt19937& rng) {
    constexpr unsigned rows = 40U, experts = 5U;
    const unsigned cap = i4::tile_rows(plan);
    // A full tile plus a ragged one, a one-row expert, an empty expert, a 17-row expert, an exact multiple.
    const Plan p = make_plan({cap + 37U, 1U, 0U, 17U, cap}, rows, cap, rng);
    const unsigned positions = static_cast<unsigned>(p.rows_of.size()), ntiles = static_cast<unsigned>(p.tiles.size());
    const Images im = make_images(experts, a, rng, experts);
    std::vector<float> x(std::size_t{rows} * H);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& v : x) v = dist(rng);
    for (unsigned k = 256U; k < 320U; ++k) x[3U * H + k] = 0.0F;  // an all-zero activation group
    x[7U * H + 1000U] = 80.0F;                                    // an outlier
    const unsigned max_tiles = ntiles + 3U;  // CTAs past the count leave at once
    const auto w = i4::workspace(rows, positions, max_tiles, H, I);
    auto* ws = device<std::uint8_t>(w.bytes);
    auto* out = device<float>(std::size_t{positions} * H);
    auto* failed = device<unsigned>(1U);
    ok(hipMemset(out, 0xff, std::size_t{positions} * H * sizeof(float)), "poison");
    ok(hipMemset(failed, 0, sizeof(unsigned)), "clear");
    const View view{upload(p.rows_of), upload(p.tiles), ntiles, upload(x), out, failed};
    const auto status = a == i4::Activation::h128 ? run<true>(view, im, rows, positions, max_tiles, plan, ws)
                                                 : run<false>(view, im, rows, positions, max_tiles, plan, ws);
    if (status.status != hipSuccess) {
        std::fprintf(stderr, "FAIL %s plan %d: %s (%s)\n", std::string(i4::word(a)).c_str(), plan, status.stage, hipGetErrorString(status.status));
        return 1;
    }
    ok(hipDeviceSynchronize(), "sync");
    std::vector<float> got(std::size_t{positions} * H);
    unsigned flag = 0;
    ok(hipMemcpy(got.data(), out, got.size() * sizeof(float), hipMemcpyDeviceToHost), "read");
    ok(hipMemcpy(&flag, failed, sizeof(flag), hipMemcpyDeviceToHost), "read flag");
    // CPU integer reference.
    std::vector<std::int8_t> tq(std::size_t{rows} * H), hq(I);
    std::vector<float> ts(std::size_t{rows} * (H / 64U)), hs(I / 64U), h(I);
    for (unsigned r = 0; r < rows; ++r) i4::quantise_row(x.data() + std::size_t{r} * H, H, a, tq.data() + std::size_t{r} * H, ts.data() + std::size_t{r} * (H / 64U));
    std::size_t differing = 0;
    for (unsigned pos = 0; pos < positions; ++pos) {
        const unsigned e = p.expert_of[pos], r = p.rows_of[pos];
        const auto* aq = tq.data() + std::size_t{r} * H;
        const auto* as = ts.data() + std::size_t{r} * (H / 64U);
        for (unsigned c = 0; c < I; ++c) {
            const float g = i4::dot(aq, as, im.codes[0].data() + e * i4::code_bytes(H, I), im.scales[0].data() + e * i4::scale_count(H, I), H, I, c);
            const float u = i4::dot(aq, as, im.codes[1].data() + e * i4::code_bytes(H, I), im.scales[1].data() + e * i4::scale_count(H, I), H, I, c);
            h[c] = g * u;
        }
        i4::quantise_row(h.data(), I, a, hq.data(), hs.data());
        for (unsigned c = 0; c < H; ++c) {
            const float want = i4::dot(hq.data(), hs.data(), im.codes[2].data() + e * i4::code_bytes(I, H), im.scales[2].data() + e * i4::scale_count(I, H), I, H, c);
            if (std::memcmp(&want, &got[std::size_t{pos} * H + c], sizeof(float)) != 0) ++differing;
        }
    }
    std::printf("%s plan %d: %u positions in %u tiles, %zu of %zu outputs differ from the CPU integer reference, row flag %u\n",
                std::string(i4::word(a)).c_str(), plan, positions, ntiles, differing, got.size(), flag);
    return differing != 0U || flag != 0U ? 1 : 0;
}

int timing(unsigned rows) {
    constexpr unsigned experts = 256U, top_k = 8U;
    std::mt19937 rng(7U);
    const unsigned positions = rows * top_k;
    const int plan = i4::plan(positions, experts);
    const unsigned cap = i4::tile_rows(plan);
    // A skewed routing histogram (weights ~ 1 / (1 + e / 32)), then expert-ordered positions.
    std::vector<double> weight(experts);
    for (unsigned e = 0; e < experts; ++e) weight[e] = 1.0 / (1.0 + e / 32.0);
    std::discrete_distribution<unsigned> pick(weight.begin(), weight.end());
    std::vector<unsigned> counts(experts, 0U);
    for (unsigned i = 0; i < positions; ++i) ++counts[pick(rng)];
    const Plan p = make_plan(counts, rows, cap, rng);
    const unsigned ntiles = static_cast<unsigned>(p.tiles.size());
    std::vector<float> x(std::size_t{rows} * H);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& v : x) v = dist(rng);
    const auto w = i4::workspace(rows, positions, ntiles, H, I);
    auto* ws = device<std::uint8_t>(w.bytes);
    auto* out = device<float>(std::size_t{positions} * H);
    auto* failed = device<unsigned>(1U);
    const auto* rows_of = upload(p.rows_of);
    const auto* tiles = upload(p.tiles);
    const auto* xd = upload(x);
    for (const auto a : {i4::Activation::h128, i4::Activation::plain}) {
        const Images im = make_images(experts, a, rng, 2U);
        const View view{rows_of, tiles, ntiles, xd, out, failed};
        double best = 1e30;
        for (unsigned it = 0; it < 12U; ++it) {
            ok(hipDeviceSynchronize(), "sync");
            const auto t0 = std::chrono::steady_clock::now();
            const auto status = a == i4::Activation::h128 ? run<true>(view, im, rows, positions, ntiles, plan, ws)
                                                         : run<false>(view, im, rows, positions, ntiles, plan, ws);
            ok(status.status, status.stage);
            ok(hipDeviceSynchronize(), "sync");
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 2U) best = std::min(best, s);
        }
        const double mac = 3.0 * static_cast<double>(positions) * H * I;  // gate, up and down of every routed pair
        std::printf("timing %s: rows %u positions %u tiles %u (plan %d, %u-row tiles): pass %.3f ms, %.1f TOPS useful (%.2f G MAC/s), "
                    "%.0f rows/s for this layer\n",
                    std::string(i4::word(a)).c_str(), rows, positions, ntiles, plan, cap, best * 1e3, 2.0 * mac / best * 1e-12,
                    mac / best * 1e-9, rows / best);
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
    const auto& caps = strix::hip::arch::detail::current_device_caps();
    if (!caps.rdna3_refusal.empty() ||
        !strix::lowprec::capabilities(strix::lowprec::device_for_gfx(caps.arch)).supports(strix::lowprec::MatrixClass::iu4))
        return 77;
    if (argc > 1 && std::string(argv[1]) == "--timing") return timing(argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 2048U);
    std::mt19937 rng(20261206U);
    int failures = 0;
    for (const auto a : {i4::Activation::h128, i4::Activation::plain})
        for (const int plan : {1, 2}) failures += oracle(a, plan, rng);
    if (failures != 0) return 1;
    std::puts("grouped iu4 g64 device test: ok");
    return 0;
}

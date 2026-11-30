// strix-kv-form-matrix-tests: the KV form registry (strix/session/kv_form_matrix.hpp) and the shared row codec
// (strix/attn/kv_row_forms.hpp) for every engine x backend:
//   - the table lists each engine/backend once, geometries are valid, every non-device cell says why;
//   - drift guard: the table's --kv capability equals each engine's own kKvCaps (supported mask, native);
//   - round trip: every bound form on every engine geometry decodes within the form's bound, BF16 tails bit for bit;
//   - read == reference: one decode attention row over the decoded cache stays within the propagated bound of the
//     FP64 attention over the BF16 rows;
//   - EXACT unchanged: no request resolves to native on every engine, every lossy request under exact is refused;
//   - --kv binding: bind_main strips the option, refuses a contract-only form with the table note, keeps native.
#include "strix/session/kv_form_matrix.hpp"

#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/profiles/ds41_rtx.hpp"
#include "strix/profiles/qwen.hpp"
#include "strix/profiles/qwen_cuda.hpp"
#include "strix/profiles/qwen_dense_cuda.hpp"
#include "strix/profiles/qwen_dense_hip.hpp"
#include "glm/load/glm_rank_defaults.hpp"
#include "minimax/engine/mm_defaults.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace kf = strix::session::kv_forms;
namespace kvp = strix::session::kv_precision;
namespace rf = strix::attn::kv_row_forms;
namespace cs = strix::attn::cache_shadow;

int failures = 0;
int checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::uint16_t bf16_bits(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffU + ((u >> 16U) & 1U);
    return std::uint16_t(u >> 16U);
}

std::string label(const kf::Row& r) {
    return std::string(kf::engine_name(r.engine)) + "/" + std::string(kf::backend_name(r.backend));
}

void table_shape() {
    for (std::uint8_t e = 0; e <= std::uint8_t(kf::Engine::gemma); ++e)
        for (std::uint8_t b = 0; b <= std::uint8_t(kf::Backend::cuda); ++b) {
            const auto n = std::count_if(kf::kRows.begin(), kf::kRows.end(), [&](const kf::Row& r) {
                return r.engine == kf::Engine(e) && r.backend == kf::Backend(b);
            });
            check(n == 1, "engine " + std::to_string(e) + " backend " + std::to_string(b) + " listed once");
        }
    for (const auto& r : kf::kRows) {
        check(r.geometry.valid(), label(r) + " geometry valid");
        for (std::size_t i = 0; i < kf::kForms.size(); ++i) {
            const auto& c = r.cells[i];
            if (c.state != kf::State::device) check(!c.note.empty(), label(r) + " non-device cell has a reason");
            if (c.state == kf::State::device) check((c.surfaces & (kf::write | kf::decode)) == (kf::write | kf::decode),
                                                    label(r) + " device cell writes and decodes");
            if (c.gate != kf::Gate::none) check(c.state == kf::State::device, label(r) + " gate verdict only on a device form");
        }
        // tier defaults name a gated form (or native / the engine's own model-defined form)
        for (const auto def : {r.fast_default, r.turbo_default}) {
            const auto i = kf::form_index(def);
            if (i < kf::kForms.size()) {
                const auto g = r.cells[i].gate;
                check(g == kf::Gate::fast_turbo || (def == r.turbo_default && g == kf::Gate::turbo),
                      label(r) + " tier default " + std::string(kvp::word(def)) + " holds a gate receipt");
            }
        }
    }
}

void drift_guard() {
    const auto same = [](kf::Engine e, kf::Backend b, const kvp::Caps& caps) {
        const auto& r = kf::row(e, b);
        check(kf::device_mask(r) == caps.supported, label(r) + " table mask == kKvCaps.supported");
        check(r.native == caps.native, label(r) + " table native == kKvCaps.native");
        check(r.caps_engine == caps.engine, label(r) + " table engine name == kKvCaps.engine");
    };
    same(kf::Engine::qwen27, kf::Backend::hip, strix::qwen35::hip_profile::kKvCaps);
    same(kf::Engine::qwen27, kf::Backend::cuda, strix::qwen35::profile::kKvCaps);
    same(kf::Engine::qwen_flash, kf::Backend::hip, strix::qwen::profile::kKvCaps);
    same(kf::Engine::qwen_flash, kf::Backend::cuda, strix::qwen::cuda_profile::kKvCaps);
    same(kf::Engine::ds41, kf::Backend::hip, strix::deepseek41::pair_defaults::kKvCaps);
    same(kf::Engine::ds41, kf::Backend::cuda, strix::ds41::rtx::profile::kKvCaps);
    same(kf::Engine::glm, kf::Backend::hip, strix::glm::rank_defaults::kKvCaps);
    same(kf::Engine::minimax, kf::Backend::hip, strix::minimax::defaults::kKvCaps);
    // gemma4 declares its caps inline in src/gemma4/engine/profile.cpp: fp32 native, fp16 | int8.
    check(kf::device_mask(kf::row(kf::Engine::nemotron, kf::Backend::hip)) ==
              (kvp::bit(kvp::Precision::fp16) | kvp::bit(kvp::Precision::int8)),
          "gemma4 table mask == fp16|int8");
}

// Random BF16 row with a few outliers (the case that stresses group scales).
std::vector<std::uint16_t> random_row(std::mt19937& gen, std::uint32_t width) {
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<std::uint16_t> row(width);
    for (std::uint32_t i = 0; i < width; ++i) {
        float x = n(gen);
        if (i % 97U == 13U) x *= 24.0F;
        row[i] = bf16_bits(x);
    }
    return row;
}

struct Encoded {
    rf::Form form;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales, tail;
    rf::PlaneRow view() { return {codes.data(), scales.data(), tail.data()}; }
};

Encoded encode(rf::Form form, const rf::Geometry& g, const std::vector<std::uint16_t>& row, unsigned& flags) {
    Encoded e{form, std::vector<std::uint8_t>(cs::code_bytes(form, g.span())), std::vector<std::uint16_t>(g.span() / cs::group),
              std::vector<std::uint16_t>(std::max(1U, g.bf16_tail))};
    flags |= rf::encode_plane(form, g, row.data(), e.view());
    return e;
}

// Round trip of one plane: every feature within bound(form, group amax), the BF16 tail bit for bit. Returns the
// largest per-feature bound (for the attention propagation).
std::vector<double> round_trip(const std::string& what, rf::Form form, const rf::Geometry& g, const std::vector<std::uint16_t>& row,
                               Encoded& e, std::vector<float>& decoded) {
    std::vector<double> bounds(g.width, 0.0);
    decoded.assign(g.width, 0.0F);
    const auto view = e.view();
    for (std::uint32_t i = 0; i < g.width; ++i) {
        const float x = cs::bf16_value(row[i]);
        const float y = rf::plane_value(form, g, view, i);
        decoded[i] = y;
        if (i >= g.span()) {
            check(bf16_bits(y) == row[i], what + " tail bit-exact");
            continue;
        }
        double amax = 0.0;
        const std::uint32_t g0 = i / cs::group * cs::group;
        for (std::uint32_t j = g0; j < g0 + cs::group; ++j) amax = std::max(amax, double(std::fabs(cs::bf16_value(row[j]))));
        bounds[i] = rf::bound(form, amax);
        if (std::fabs(double(x) - double(y)) > bounds[i] + 1e-30) {
            check(false, what + " feature " + std::to_string(i) + " within bound");
            return bounds;
        }
    }
    return bounds;
}

// Softmax attention of one query (dim features) over n rows: FP64.
std::vector<double> attend(const std::vector<double>& q, const std::vector<std::vector<double>>& k,
                           const std::vector<std::vector<double>>& v) {
    const double scale = 1.0 / std::sqrt(double(q.size()));
    std::vector<double> s(k.size());
    double m = -1e300;
    for (std::size_t r = 0; r < k.size(); ++r) {
        double dot = 0.0;
        for (std::size_t i = 0; i < q.size(); ++i) dot += q[i] * k[r][i];
        s[r] = dot * scale;
        m = std::max(m, s[r]);
    }
    double z = 0.0;
    for (auto& x : s) z += (x = std::exp(x - m));
    std::vector<double> o(v[0].size(), 0.0);
    for (std::size_t r = 0; r < k.size(); ++r)
        for (std::size_t i = 0; i < o.size(); ++i) o[i] += s[r] / z * v[r][i];
    return o;
}

void codec_and_read() {
    std::mt19937 gen(20261130U);
    for (const auto& r : kf::kRows) {
        if (r.backend != kf::Backend::hip && r.engine != kf::Engine::qwen27) continue;  // geometry is backend-independent
        const auto& g = r.geometry;
        for (std::size_t fi = 0; fi < kf::kForms.size(); ++fi) {
            const auto& cell = r.cells[fi];
            if (cell.state == kf::State::not_applicable || cell.state == kf::State::no_engine) continue;
            const rf::Form form = kf::row_form(kf::kForms[fi]);
            const std::string what = label(r) + " " + std::string(kvp::word(kf::kForms[fi]));
            check(rf::position_bytes(form, g) < rf::position_bytes(rf::Form::none, g), what + " saves bytes vs BF16");
            if (g.store == rf::Store::latent && form == rf::Form::k8v4)
                check(rf::position_bytes(form, g) == rf::position_bytes(rf::Form::kv8, g), what + " k8v4 latent == int8 latent");
            // One attention row: n positions, decode query per KV head (heads) or one latent query.
            constexpr std::uint32_t n = 48;
            const std::uint32_t heads = g.store == rf::Store::heads ? g.width / g.head_dim : 1U;
            const std::uint32_t kdim = g.store == rf::Store::heads ? g.head_dim : g.width;
            const std::uint32_t vdim = g.store == rf::Store::heads ? g.head_dim : g.span();
            std::vector<std::vector<std::vector<double>>> k_ref(heads), v_ref(heads), k_q(heads), v_q(heads);
            std::vector<double> k_err(heads, 0.0), v_err(heads, 0.0), v_max(heads, 0.0);
            std::vector<std::vector<double>> q(heads, std::vector<double>(kdim));
            std::normal_distribution<double> nd(0.0, 1.0);
            for (auto& qh : q)
                for (auto& x : qh) x = nd(gen);
            unsigned flags = 0U;
            for (std::uint32_t p = 0; p < n; ++p) {
                for (std::uint32_t plane = 0; plane < g.planes(); ++plane) {
                    const auto row = random_row(gen, g.width);
                    const rf::Form pf = rf::plane_form(form, g.store, plane != 0U);
                    auto enc = encode(pf, g, row, flags);
                    std::vector<float> dec;
                    const auto bounds = round_trip(what + (plane ? " V" : " K"), pf, g, row, enc, dec);
                    for (std::uint32_t h = 0; h < heads; ++h) {
                        const std::uint32_t base = g.store == rf::Store::heads ? h * g.head_dim : 0U;
                        const bool as_key = plane == 0U;
                        const bool as_value = g.store == rf::Store::latent || plane == 1U;
                        if (as_key) {
                            std::vector<double> kr(kdim), kq(kdim);
                            double e = 0.0;
                            for (std::uint32_t i = 0; i < kdim; ++i) {
                                kr[i] = cs::bf16_value(row[base + i]);
                                kq[i] = dec[base + i];
                                e += std::fabs(q[h][i]) * bounds[base + i];
                            }
                            k_ref[h].push_back(kr);
                            k_q[h].push_back(kq);
                            k_err[h] = std::max(k_err[h], e / std::sqrt(double(kdim)));
                        }
                        if (as_value) {
                            std::vector<double> vr(vdim), vq(vdim);
                            for (std::uint32_t i = 0; i < vdim; ++i) {
                                vr[i] = cs::bf16_value(row[base + i]);
                                vq[i] = dec[base + i];
                                v_err[h] = std::max(v_err[h], bounds[base + i]);
                                v_max[h] = std::max(v_max[h], std::fabs(vq[i]));
                            }
                            v_ref[h].push_back(vr);
                            v_q[h].push_back(vq);
                        }
                    }
                }
            }
            check(flags == 0U, what + " no encode flags on finite rows");
            for (std::uint32_t h = 0; h < heads; ++h) {
                const auto o_ref = attend(q[h], k_ref[h], v_ref[h]);
                const auto o_q = attend(q[h], k_q[h], v_q[h]);
                // |w - w'| <= (e^{2 dS} - 1) w; |o - o'| <= (e^{2 dS} - 1) max|v'| + max e_v
                const double limit = (std::exp(2.0 * k_err[h]) - 1.0) * v_max[h] + v_err[h] + 1e-9;
                double worst = 0.0;
                for (std::size_t i = 0; i < o_ref.size(); ++i) worst = std::max(worst, std::fabs(o_ref[i] - o_q[i]));
                check(worst <= limit, what + " head " + std::to_string(h) + " read == reference within bound (" +
                                          std::to_string(worst) + " > " + std::to_string(limit) + ")");
            }
        }
    }
}

void exact_unchanged() {
    for (const auto& r : kf::kRows) {
        const auto res = kf::resolve(r.engine, r.backend, strix::profile::Name::standard, kvp::Request{});
        check(res.precision == r.native && !res.changes_output(), label(r) + " exact keeps native KV");
        for (const auto p : kf::kForms) {
            kvp::Request req;
            kvp::set(req, kvp::word(p));
            bool refused = false;
            try {
                (void)kf::resolve(r.engine, r.backend, strix::profile::Name::standard, req);
            } catch (const kvp::RequestError&) {
                refused = true;
            }
            check(refused, label(r) + " exact refuses --kv " + std::string(kvp::word(p)));
        }
    }
    // Tier defaults through the table: Qwen 27B HIP FAST int8 / TURBO int4 (gate receipts), others native.
    const auto q27 = [](strix::profile::Name t) { return kf::resolve(kf::Engine::qwen27, kf::Backend::hip, t, kvp::Request{}).precision; };
    check(q27(strix::profile::Name::fast) == kvp::Precision::int8, "qwen27 hip fast default int8");
    check(q27(strix::profile::Name::turbo) == kvp::Precision::int4, "qwen27 hip turbo default int4");
    check(kf::resolve(kf::Engine::hy4, kf::Backend::hip, strix::profile::Name::turbo, kvp::Request{}).precision == kvp::Precision::bf16,
          "hy4 turbo keeps native (no receipt)");
}

void bind_main_flag() {
    {
        std::vector<std::string> args{"strix-hy4-rank", "--profile", "turbo", "--kv", "int4", "--model", "x"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        int argc = int(argv.size());
        bool refused = false;
        try {
            (void)kf::bind_main(argc, argv.data(), kf::Engine::hy4, kf::Backend::hip);
        } catch (const kvp::RequestError& e) {
            refused = std::string(e.what()).find("contract") != std::string::npos;
        }
        check(refused, "hy4 --kv int4 refused with the table state");
    }
    {
        std::vector<std::string> args{"strix-ernie-rank", "--kv", "bf16", "--profile", "fast"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        int argc = int(argv.size());
        const auto res = kf::bind_main(argc, argv.data(), kf::Engine::ernie, kf::Backend::hip);
        check(argc == 3 && res.precision == kvp::Precision::bf16, "ernie --kv bf16 accepted and stripped");
    }
    {
        kvp::Request req;
        kvp::set(req, "int4");
        bool refused = false;
        try {
            (void)kf::resolve(kf::Engine::ds41, kf::Backend::hip, strix::profile::Name::turbo, req);
        } catch (const kvp::RequestError& e) {
            refused = std::string(e.what()).find("model-defined") != std::string::npos;
        }
        check(refused, "ds41 --kv int4 refused as model-defined KV");
    }
}

}  // namespace

int main() {
    table_shape();
    drift_guard();
    codec_and_read();
    exact_unchanged();
    bind_main_flag();
    if (failures != 0) {
        std::fprintf(stderr, "strix-kv-form-matrix-tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("strix-kv-form-matrix-tests: PASS (%d checks)\n", checks);
    return 0;
}

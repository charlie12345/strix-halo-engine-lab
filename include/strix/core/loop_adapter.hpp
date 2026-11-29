#pragma once
// Loop adapter sidecar: the trained tensors a looped checkpoint adds over a frozen base (strix/core/loop_plan.hpp).
//
// Models are data: the [loop.adapter] file of a model specification is a safetensors sidecar beside the GGUF base.
// This header maps its tensor names (header only, no payload) onto roles of the shared dense core and validates the
// shapes against the LoopPlan and the trunk dimensions, so an engine binds roles, never names.
//
// Layout read ("gated_workspace" sidecar, version 2):
//   workspace_entry.{norm_a,norm_s}.weight [H]          entry RMSNorm weights
//   workspace_entry.entry_a [Re, 2H], entry_b [H, Re]   low-rank entry over [h ; h0]
//   workspace_entry.g_{mix,state}_base [H], _pass [P-1, H], _rem [P-1, H]   per-pass gates
//   core_steps.<s>.mixer.{norm.weight,gamma,delta_kappa} [H], {gamma,dkappa}_{pass,rem} [P-1, H],
//                        mix_a [Rm, H], mix_b [H, Rm]   cross-pass mixer after core step s
//   core_steps.<s>.layer.<site>.{lora_a [R, in], lora_b [out, R], pass_delta [P-1, R], rem_delta [P-1, R]}
//   coda.<c>.<site>.{lora_a, lora_b}                      plain LoRA on the coda layers (core end + c)
// with s = 0..core layers-1 (physical layer first + s), P = passes_max of the adapter (P-1 conditioning rows).
//
// What this header does NOT fix: the arithmetic of the entry gate, the mixer and the per-pass conditioning. Their
// names and shapes are known; their formula is not documented by the publisher, so loop_adapter_semantics_known
// stays false and engines must refuse to execute an adapter until a reviewed formula lands here (host reference
// first, then the HIP/CUDA bodies). The plain LoRA term (y += alpha/rank * B (A x)) is standard and provided.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "strix/core/loop_plan.hpp"

namespace strix::core {

inline constexpr bool loop_adapter_semantics_known = false;

// One tensor of the sidecar header (name, dtype, row-major extents, payload byte range).
struct AdapterTensorInfo {
    std::string name, dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset = 0, bytes = 0;
};

// Projection sites of the dense trunk an adapter may adapt (GDN layers: linear_attn.*, full attention: self_attn.*).
enum class AdapterSite : std::uint8_t {
    gdn_qkv, gdn_a, gdn_b, gdn_out, attn_q, attn_k, attn_v, attn_o, mlp_up, mlp_down, count
};
inline constexpr std::string_view adapter_site_name(AdapterSite s) {
    constexpr std::string_view names[] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
        "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.up_proj", "mlp.down_proj"};
    return names[static_cast<unsigned>(s)];
}

struct AdapterLora {
    const AdapterTensorInfo* a = nullptr;           // [rank, in]
    const AdapterTensorInfo* b = nullptr;           // [out, rank]
    const AdapterTensorInfo* pass_delta = nullptr;  // [P-1, rank] (core steps only)
    const AdapterTensorInfo* rem_delta = nullptr;   // [P-1, rank]
    std::uint64_t in = 0, out = 0, rank = 0;
};

struct AdapterMixer {
    const AdapterTensorInfo *norm = nullptr, *gamma = nullptr, *delta_kappa = nullptr;
    const AdapterTensorInfo *gamma_pass = nullptr, *gamma_rem = nullptr, *dkappa_pass = nullptr,
                            *dkappa_rem = nullptr;
    const AdapterTensorInfo *mix_a = nullptr, *mix_b = nullptr;  // [Rm, H], [H, Rm]
};

struct AdapterEntry {
    const AdapterTensorInfo *norm_a = nullptr, *norm_s = nullptr, *entry_a = nullptr, *entry_b = nullptr;
    const AdapterTensorInfo *g_mix_base = nullptr, *g_mix_pass = nullptr, *g_mix_rem = nullptr;
    const AdapterTensorInfo *g_state_base = nullptr, *g_state_pass = nullptr, *g_state_rem = nullptr;
};

struct AdapterLayer {
    unsigned layer = 0;  // physical layer index
    bool core = false;   // inside the looped range (conditioned LoRA + mixer) or coda (plain LoRA)
    std::map<AdapterSite, AdapterLora> lora;
    std::optional<AdapterMixer> mixer;
};

// The mapped sidecar. Pointers refer into `tensors` (keep the map alive and unmoved-from while bound).
struct LoopAdapterMap {
    std::vector<AdapterTensorInfo> tensors;
    unsigned hidden = 0, entry_rank = 0, mixer_rank = 0, lora_rank = 0, conditioning_rows = 0;
    unsigned anchor_layer = 0;  // h0 = output of layer first-1 (the mixer anchor)
    AdapterEntry entry;
    std::vector<AdapterLayer> layers;  // core layers first..last, then coda layers in order
    std::uint64_t parameters = 0, payload_bytes = 0;

    [[nodiscard]] const AdapterLayer* find(unsigned layer) const {
        for (const auto& l : layers) if (l.layer == layer) return &l;
        return nullptr;
    }
    [[nodiscard]] unsigned max_passes() const { return conditioning_rows + 1U; }
};

namespace loop_adapter_detail {
[[noreturn]] inline void bad(const std::string& name, const std::string& why) {
    throw std::invalid_argument("loop adapter tensor " + name + ": " + why);
}
inline bool starts(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
inline std::string dims(const std::vector<std::uint64_t>& s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
    return out + "]";
}
inline void want(const AdapterTensorInfo& t, std::initializer_list<std::uint64_t> shape) {
    if (!std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()))
        bad(t.name, "shape " + dims(t.shape) + " expected " + dims(std::vector<std::uint64_t>(shape)));
}
inline std::uint64_t elements(const AdapterTensorInfo& t) {
    std::uint64_t n = 1;
    for (const auto d : t.shape) n *= d;
    return n;
}
inline std::optional<AdapterSite> site_of(std::string_view s) {
    for (unsigned i = 0; i < static_cast<unsigned>(AdapterSite::count); ++i)
        if (s == adapter_site_name(static_cast<AdapterSite>(i))) return static_cast<AdapterSite>(i);
    return std::nullopt;
}
// "<prefix>.<n>.<rest>" -> n, rest
inline bool split_index(std::string_view name, std::string_view prefix, unsigned& n, std::string_view& rest) {
    if (!loop_adapter_detail::starts(name, prefix)) return false;
    name.remove_prefix(prefix.size());
    const auto dot = name.find('.');
    if (dot == 0 || dot == std::string_view::npos) return false;
    unsigned v = 0;
    for (const char c : name.substr(0, dot)) {
        if (c < '0' || c > '9' || v > 100000U) return false;
        v = v * 10U + static_cast<unsigned>(c - '0');
    }
    n = v;
    rest = name.substr(dot + 1);
    return true;
}
}  // namespace loop_adapter_detail

// Maps and validates a sidecar header for `plan` (looped range first..end-1) over a trunk of `hidden` width.
// Every tensor must be F32/BF16/F16 and claimed by a role; unknown names, shape mismatches, a mixer missing on a
// core step and coda layers past the trunk are std::invalid_argument naming the tensor.
[[nodiscard]] inline LoopAdapterMap map_loop_adapter(std::vector<AdapterTensorInfo> tensors, const LoopPlan& plan,
                                                     unsigned hidden) {
    using namespace loop_adapter_detail;
    if (plan.end <= plan.first || plan.first == 0) throw std::invalid_argument("loop adapter needs a looped range after layer 0");
    LoopAdapterMap m;
    m.tensors = std::move(tensors);
    m.hidden = hidden;
    m.anchor_layer = plan.first - 1U;
    const unsigned core_layers = plan.end - plan.first;
    std::map<unsigned, AdapterLayer> core, coda;
    for (const auto& t : m.tensors) {
        if (t.dtype != "F32" && t.dtype != "BF16" && t.dtype != "F16") bad(t.name, "dtype " + t.dtype);
        m.parameters += elements(t);
        m.payload_bytes += t.bytes;
        std::string_view name = t.name, rest;
        unsigned n = 0;
        if (loop_adapter_detail::starts(name, "workspace_entry.")) {
            const auto f = name.substr(16);
            auto& e = m.entry;
            const AdapterTensorInfo** slot = f == "norm_a.weight" ? &e.norm_a : f == "norm_s.weight" ? &e.norm_s
                : f == "entry_a" ? &e.entry_a : f == "entry_b" ? &e.entry_b : f == "g_mix_base" ? &e.g_mix_base
                : f == "g_mix_pass" ? &e.g_mix_pass : f == "g_mix_rem" ? &e.g_mix_rem
                : f == "g_state_base" ? &e.g_state_base : f == "g_state_pass" ? &e.g_state_pass
                : f == "g_state_rem" ? &e.g_state_rem : nullptr;
            if (!slot) bad(t.name, "unknown entry field");
            *slot = &t;
            continue;
        }
        const bool is_core = split_index(name, "core_steps.", n, rest);
        const bool is_coda = !is_core && split_index(name, "coda.", n, rest);
        if (!is_core && !is_coda) bad(t.name, "unknown role");
        const unsigned layer = is_core ? plan.first + n : plan.end + n;
        if (is_core && n >= core_layers) bad(t.name, "core step past the looped range");
        if (is_coda && layer >= plan.layers) bad(t.name, "coda layer past the trunk");
        auto& l = (is_core ? core : coda)[layer];
        l.layer = layer;
        l.core = is_core;
        if (is_core && loop_adapter_detail::starts(rest, "mixer.")) {
            if (!l.mixer) l.mixer.emplace();
            auto& x = *l.mixer;
            const auto f = rest.substr(6);
            const AdapterTensorInfo** slot = f == "norm.weight" ? &x.norm : f == "gamma" ? &x.gamma
                : f == "delta_kappa" ? &x.delta_kappa : f == "gamma_pass" ? &x.gamma_pass
                : f == "gamma_rem" ? &x.gamma_rem : f == "dkappa_pass" ? &x.dkappa_pass
                : f == "dkappa_rem" ? &x.dkappa_rem : f == "mix_a" ? &x.mix_a : f == "mix_b" ? &x.mix_b : nullptr;
            if (!slot) bad(t.name, "unknown mixer field");
            *slot = &t;
            continue;
        }
        if (is_core) {
            if (!loop_adapter_detail::starts(rest, "layer.")) bad(t.name, "unknown core role");
            rest.remove_prefix(6);
        }
        const auto dot = rest.rfind('.');
        if (dot == std::string_view::npos) bad(t.name, "unknown site");
        const auto site = site_of(rest.substr(0, dot));
        if (!site) bad(t.name, "unknown projection site");
        auto& lora = l.lora[*site];
        const auto f = rest.substr(dot + 1);
        if (f == "lora_a") lora.a = &t;
        else if (f == "lora_b") lora.b = &t;
        else if (is_core && f == "pass_delta") lora.pass_delta = &t;
        else if (is_core && f == "rem_delta") lora.rem_delta = &t;
        else bad(t.name, "unknown LoRA field");
    }
    // Entry: ranks and conditioning rows come from the data, then every shape is checked against them.
    auto& e = m.entry;
    for (const auto* p : {e.norm_a, e.norm_s, e.entry_a, e.entry_b, e.g_mix_base, e.g_mix_pass, e.g_mix_rem,
                          e.g_state_base, e.g_state_pass, e.g_state_rem})
        if (!p) throw std::invalid_argument("loop adapter: workspace_entry is incomplete");
    if (e.entry_a->shape.size() != 2 || e.g_mix_pass->shape.size() != 2) bad(e.entry_a->name, "rank-2 expected");
    m.entry_rank = static_cast<unsigned>(e.entry_a->shape[0]);
    m.conditioning_rows = static_cast<unsigned>(e.g_mix_pass->shape[0]);
    const std::uint64_t h = hidden, P = m.conditioning_rows, Re = m.entry_rank;
    want(*e.norm_a, {h}); want(*e.norm_s, {h}); want(*e.entry_a, {Re, 2 * h}); want(*e.entry_b, {h, Re});
    for (const auto* p : {e.g_mix_base, e.g_state_base}) want(*p, {h});
    for (const auto* p : {e.g_mix_pass, e.g_mix_rem, e.g_state_pass, e.g_state_rem}) want(*p, {P, h});
    if (m.max_passes() < plan.passes)
        throw std::invalid_argument("loop adapter conditions " + std::to_string(m.max_passes()) +
                                    " passes, plan asks " + std::to_string(plan.passes));
    // Core steps: one mixer each, conditioned LoRA.
    for (unsigned s = 0; s < core_layers; ++s) {
        const auto it = core.find(plan.first + s);
        if (it == core.end() || !it->second.mixer)
            throw std::invalid_argument("loop adapter: core step " + std::to_string(s) + " has no mixer");
        const auto& x = *it->second.mixer;
        for (const auto* p : {x.norm, x.gamma, x.delta_kappa, x.gamma_pass, x.gamma_rem, x.dkappa_pass, x.dkappa_rem,
                              x.mix_a, x.mix_b})
            if (!p) throw std::invalid_argument("loop adapter: core step " + std::to_string(s) + " mixer incomplete");
        if (x.mix_a->shape.empty()) bad(x.mix_a->name, "rank-2 expected");
        const std::uint64_t Rm = x.mix_a->shape[0];
        if (m.mixer_rank == 0) m.mixer_rank = static_cast<unsigned>(Rm);
        if (Rm != m.mixer_rank) bad(x.mix_a->name, "mixer rank differs between steps");
        for (const auto* p : {x.norm, x.gamma, x.delta_kappa}) want(*p, {h});
        for (const auto* p : {x.gamma_pass, x.gamma_rem, x.dkappa_pass, x.dkappa_rem}) want(*p, {P, h});
        want(*x.mix_a, {Rm, h}); want(*x.mix_b, {h, Rm});
    }
    for (auto* group : {&core, &coda})
        for (auto& [layer, l] : *group) {
            for (auto& [site, lora] : l.lora) {
                const std::string where = "layer " + std::to_string(layer) + " " + std::string(adapter_site_name(site));
                if (!lora.a || !lora.b) throw std::invalid_argument("loop adapter: " + where + " lacks lora_a/lora_b");
                if (lora.a->shape.size() != 2 || lora.b->shape.size() != 2) bad(lora.a->name, "rank-2 expected");
                lora.rank = lora.a->shape[0];
                lora.in = lora.a->shape[1];
                lora.out = lora.b->shape[0];
                want(*lora.b, {lora.out, lora.rank});
                if (m.lora_rank == 0) m.lora_rank = static_cast<unsigned>(lora.rank);
                if (lora.rank != m.lora_rank) bad(lora.a->name, "LoRA rank differs between sites");
                if (l.core) {
                    if (!lora.pass_delta || !lora.rem_delta)
                        throw std::invalid_argument("loop adapter: " + where + " lacks pass/rem conditioning");
                    want(*lora.pass_delta, {P, lora.rank}); want(*lora.rem_delta, {P, lora.rank});
                }
                const bool gdn = site <= AdapterSite::gdn_out;
                if (gdn && (l.lora.count(AdapterSite::attn_q) != 0 || l.lora.count(AdapterSite::attn_o) != 0))
                    bad(lora.a->name, "GDN and attention sites on one layer");
                const bool reads_hidden = site != AdapterSite::gdn_out && site != AdapterSite::attn_o &&
                                          site != AdapterSite::mlp_down;
                if (reads_hidden && lora.in != h)
                    bad(lora.a->name, "input width " + std::to_string(lora.in) + " is not the hidden width");
                if (!reads_hidden && lora.out != h)
                    bad(lora.b->name, "output width " + std::to_string(lora.out) + " is not the hidden width");
            }
            m.layers.push_back(std::move(l));
        }
    return m;
}

// Standard LoRA term over one row: y[out] += scale * B (A x), scale = alpha / rank. FP32 accumulation, fixed order
// (rank-major dot, then out rows), the host reference the HIP/CUDA bodies are compared against.
inline void lora_row_reference(std::span<const float> x, std::span<const float> a, std::span<const float> b,
                               std::size_t rank, float scale, std::span<float> y, std::span<float> scratch) {
    const std::size_t in = x.size(), out = y.size();
    if (a.size() != rank * in || b.size() != out * rank || scratch.size() < rank)
        throw std::invalid_argument("lora_row_reference: extents");
    for (std::size_t r = 0; r < rank; ++r) {
        float acc = 0.0F;
        for (std::size_t i = 0; i < in; ++i) acc += a[r * in + i] * x[i];
        scratch[r] = acc;
    }
    for (std::size_t o = 0; o < out; ++o) {
        float acc = 0.0F;
        for (std::size_t r = 0; r < rank; ++r) acc += b[o * rank + r] * scratch[r];
        y[o] += scale * acc;
    }
}

}  // namespace strix::core

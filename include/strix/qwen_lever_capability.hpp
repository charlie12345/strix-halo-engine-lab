#pragma once

// Capability of a Qwen-family checkpoint for the decode lever set, from its described contract and its tensor types.
// Backend-neutral: every predicate is the existing whole-model admission of that lever (the same function the decode
// startup runs before residency), so a lever is admitted here exactly when its startup admission would accept the file.
// EXACT levers are bitwise the lever-off arithmetic (each has a device test against its off path); the A8 routed set is
// a separate numerical identity (int8 activations) and is reported apart so that only an explicit FAST request uses it.

#include "strix/gdn_output_admission.hpp"
#include "strix/hip_model_residency.hpp"
#include "strix/lane_chain_hyper_output.hpp"
#include "strix/model_contract.hpp"
#include "strix/model_manifest.hpp"
#include "strix/moe_q4k_a8_runtime.hpp"
#include "strix/q8_projection_manifest.hpp"
#include "strix/qsa_input_prefetch.hpp"
#include "strix/shared_expert_prefetch.hpp"
#include "strix/wave_router_contract.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::qwen_lever {

enum class Mode : std::uint8_t { off, exact, fast };

// STRIX_QWEN_LEVER_CAPABILITY overrides the tier default (tier_mode below): 0/off = no capability levers (the tester's
// off switch: only the qualified Flash Next content gets the automatic profile), exact = capability-admitted EXACT
// levers, fast = exact + the A8 routed set. Unset (or empty) = the tier decides. Any other value is refused; the CLI and
// the server read it once at startup (decode_cli::parse_options), never per resolve.
[[nodiscard]] inline std::optional<Mode> parse_switch(const char* value) {
    if (value == nullptr) return std::nullopt;
    const std::string_view v(value);
    if (v.empty()) return std::nullopt;
    if (v == "0" || v == "off") return Mode::off;
    if (v == "exact" || v == "1") return Mode::exact;
    if (v == "fast") return Mode::fast;
    throw std::invalid_argument("STRIX_QWEN_LEVER_CAPABILITY must be 0, exact or fast (got '" + std::string(v) + "')");
}
// STRIX_QWEN_LEVER_EXT (default all, read once at startup like the switch above): EXACT extensions of the set, each
// bitwise its incumbent path (device memcmp tests), applied only with the capability set (exact or fast):
//   hc-q8-inject   typed HC projections also take a Q8_0 injection tensor (Qwen4 packs; the generic path decodes
//                  the same Q8_0 block), which unlocks hc-typed, hc-q8-output and hc-lane-chain on those packs
//   hc-lane-proj   HC down/inject projections as one ascending lane chain per output (typed projections only)
//   moe-wave-rows  routed experts with one wave per output row (the 256 virtual leaves + tree of the block GEMV)
// Value: unset = all (the default), 0/off/empty = none (tester's off switch), all, or a comma list of the names.
// Anything else is a startup refusal.
struct Extensions {
    bool hc_q8_inject = false;
    bool hc_lane_projection = false;
    bool moe_wave_rows = false;
    [[nodiscard]] bool any() const noexcept { return hc_q8_inject || hc_lane_projection || moe_wave_rows; }
};
[[nodiscard]] inline Extensions parse_extensions(const char* value) {
    Extensions e;
    if (value == nullptr) return Extensions{true, true, true};
    const std::string_view v(value);
    if (v.empty() || v == "0" || v == "off") return e;
    if (v == "all") return Extensions{true, true, true};
    std::size_t begin = 0;
    while (begin <= v.size()) {
        const auto end = std::min(v.find(',', begin), v.size());
        const auto name = v.substr(begin, end - begin);
        if (name == "hc-q8-inject") e.hc_q8_inject = true;
        else if (name == "hc-lane-proj") e.hc_lane_projection = true;
        else if (name == "moe-wave-rows") e.moe_wave_rows = true;
        else throw std::invalid_argument("STRIX_QWEN_LEVER_EXT must be 0, all or a comma list of hc-q8-inject, "
            "hc-lane-proj, moe-wave-rows (got '" + std::string(v) + "')");
        begin = end + 1U;
    }
    return e;
}
[[nodiscard]] constexpr std::string_view mode_name(Mode m) noexcept {
    return m == Mode::exact ? "exact" : m == Mode::fast ? "fast" : "off";
}
// Default lever set of a quality tier (same rule for every model, AGENTS.md tiers): EXACT and quality take only the
// levers bitwise equal to their off path; FAST takes the A8 routed set only once the contract holds a gate v2 PASS
// (`fast_gate_v2`), else the EXACT set; TURBO takes the A8 routed set (lossy, TURBO's own warning and gate).
enum class Tier : std::uint8_t { exact, quality, fast, turbo };
[[nodiscard]] constexpr Mode tier_mode(Tier tier, bool fast_gate_v2) noexcept {
    switch (tier) {
    case Tier::exact:
    case Tier::quality: return Mode::exact;
    case Tier::fast: return fast_gate_v2 ? Mode::fast : Mode::exact;
    case Tier::turbo: return Mode::fast;
    }
    return Mode::exact;
}
// EXACT and quality stay exact by construction: an explicit A8 routed set (switch = fast, lossy) under those tiers is one
// startup refusal, never a silent override of the tier. off/exact are admitted under every tier.
inline void check_switch_tier(std::optional<Mode> explicit_mode, Tier tier) {
    if (explicit_mode == Mode::fast && (tier == Tier::exact || tier == Tier::quality))
        throw std::invalid_argument(std::string("STRIX_QWEN_LEVER_CAPABILITY=fast (A8 routed set, lossy) is refused under --profile ") +
            (tier == Tier::exact ? "exact" : "quality") + "; use the FAST or TURBO tier");
}

struct Capability {
    // EXACT hyper-connection chain (parallel -> staged -> fused -> typed -> prefetch rows -> Q8 output -> lane chain).
    bool hyper_parallel = false;       // parallel + staged + fused projections: runtime hc/rank/hidden
    bool hyper_typed = false;          // typed projection + typed row prefetch: Q8_0 down, F32 inject
    bool hyper_q8_output = false;      // Q8_0 up, rank % 32
    bool hyper_lane_chain = false;     // >= 1 lane-chain eligible mixer
    // EXACT router.
    bool router_parallel = false;
    bool router_wave = false;          // no expert groups / selection bias, E <= 512, K <= 32
    // EXACT Q8 projection views.
    bool lm_head_q8 = false;           // virtual Q8 head (single Q8_0 head)
    bool lm_head_wave8 = false;        // prefetch + wave8 head
    bool gdn_input_q8 = false;         // virtual + prefetch GDN input
    bool gdn_input_wave8 = false;
    bool gdn_output_q8 = false;
    bool gdn_output_wave8 = false;
    bool qsa_input_prefetch = false;
    bool qsa_output_wave8 = false;
    bool shared_expert_prefetch = false;
    // A8 routed identity (FAST unless the content is the qualified one): Q4_K gate/up A8, grouped exact Q5_1 down,
    // slot-parallel Q5_1 down, batched activation.
    bool a8_gate_up = false;
    bool a8_q51_down = false;
    // STRIX_QWEN_LEVER_EXT (Extensions, default all): EXACT, admitted unless the ext switch is 0.
    bool hyper_lane_projection = false;  // hc-lane-proj: typed, width % 256, rank <= 512
    bool moe_wave_rows = false;          // moe-wave-rows: routed kinds in the wave set
    std::string first_missing;         // first lever the file cannot take, with the admission's reason

    [[nodiscard]] bool exact_complete() const noexcept {
        return hyper_parallel && hyper_typed && hyper_q8_output && hyper_lane_chain && router_parallel && router_wave &&
            lm_head_q8 && lm_head_wave8 && gdn_input_q8 && gdn_input_wave8 && gdn_output_q8 && gdn_output_wave8 &&
            qsa_input_prefetch && qsa_output_wave8 && shared_expert_prefetch;
    }
    // Stable digest of the admitted set (both pair ranks must print the same one).
    [[nodiscard]] std::uint32_t digest() const noexcept {
        const bool bits[] = {hyper_parallel, hyper_typed, hyper_q8_output, hyper_lane_chain, router_parallel,
            router_wave, lm_head_q8, lm_head_wave8, gdn_input_q8, gdn_input_wave8, gdn_output_q8, gdn_output_wave8,
            qsa_input_prefetch, qsa_output_wave8, shared_expert_prefetch, a8_gate_up, a8_q51_down,
            hyper_lane_projection, moe_wave_rows};
        std::uint32_t d = 0;
        for (std::uint32_t i = 0; i < sizeof(bits) / sizeof(bits[0]); ++i) d |= (bits[i] ? 1U : 0U) << i;
        return d;
    }
    [[nodiscard]] std::string admitted_list() const {
        std::string s;
        const auto add = [&](bool on, const char* name) { if (on) { if (!s.empty()) s += ','; s += name; } };
        add(hyper_parallel, "hc-parallel"); add(hyper_typed, "hc-typed"); add(hyper_q8_output, "hc-q8-output");
        add(hyper_lane_chain, "hc-lane-chain"); add(router_parallel, "router-parallel"); add(router_wave, "router-wave");
        add(lm_head_q8, "head-q8"); add(lm_head_wave8, "head-wave8"); add(gdn_input_q8, "gdn-in-q8");
        add(gdn_input_wave8, "gdn-in-wave8"); add(gdn_output_q8, "gdn-out-q8"); add(gdn_output_wave8, "gdn-out-wave8");
        add(qsa_input_prefetch, "qsa-in-prefetch"); add(qsa_output_wave8, "qsa-out-wave8");
        add(shared_expert_prefetch, "shared-prefetch"); add(a8_gate_up, "a8-gate-up"); add(a8_q51_down, "a8-q51-down");
        add(hyper_lane_projection, "hc-lane-proj"); add(moe_wave_rows, "moe-wave-rows");
        return s.empty() ? std::string("none") : s;
    }
};

// moe-wave-rows kind set as ggml-type bit masks over all trunk layers (mirrors wave_rows_kinds of the HIP launcher):
// gate/up kinds in {Q4_K 12, Q5_K 13, Q8_0 8} with the same set for gate and up, down kinds in {Q5_1 7, Q8_0 8,
// Q5_K 13}. A layer whose own gate and up kinds differ keeps the incumbent launches (the launcher checks per layer).
[[nodiscard]] constexpr bool moe_wave_rows_kinds(std::uint32_t gate_mask, std::uint32_t up_mask,
    std::uint32_t down_mask) noexcept {
    constexpr std::uint32_t gate_up_set = (1U << 12U) | (1U << 13U) | (1U << 8U);
    constexpr std::uint32_t down_set = (1U << 7U) | (1U << 8U) | (1U << 13U);
    return gate_mask != 0U && gate_mask == up_mask && (gate_mask & gate_up_set) == gate_mask && down_mask != 0U &&
        (down_mask & down_set) == down_mask;
}

namespace detail {
template <typename F>
bool admits(F&& admission, std::string& first_missing, const char* lever) {
    try {
        admission();
        return true;
    } catch (const std::exception& e) {
        if (first_missing.empty()) first_missing = std::string(lever) + ": " + e.what();
        return false;
    }
}
inline bool hc_tensor(std::string_view name, std::string_view kind) {
    // blk.N.hc_{attn,ffn}_<kind>.weight and output_hc_<kind>.weight (the final mixer has no injection).
    const std::string attn = "hc_attn_" + std::string(kind) + ".", ffn = "hc_ffn_" + std::string(kind) + ".";
    return name.find(attn) != std::string_view::npos || name.find(ffn) != std::string_view::npos ||
        name.starts_with("output_hc_" + std::string(kind) + ".");
}
} // namespace detail

// Trunk tensors only: the MTP layer (layer >= hidden_layers) has its own sidecar admission.
[[nodiscard]] inline Capability capability(const ModelContract& model, const ModelManifest& manifest,
    const gguf::FileInfo& info, bool has_a8_runtime, Extensions ext = {}) {
    Capability c;
    auto& miss = c.first_missing;
    if (const auto error = model.validate(); !error.empty()) {
        miss = "contract: " + error;
        return c;
    }
    if (!manifest.layout_identity || model_manifest_layout_identity(manifest) != manifest.layout_identity) {
        miss = "manifest: layout identity";
        return c;
    }
    const auto trunk = [&](const ManifestTensor& t) { return !t.layer || *t.layer < model.hidden_layers; };
    // Hyper-connection chain: the launcher's bounds (hc <= 8, rank <= 512) and per-tensor formats.
    c.hyper_parallel = detail::admits([&] {
        if (model.hc_count < 2 || model.hc_count > 8 || model.hc_lowrank == 0 || model.hc_lowrank > 512 ||
            model.hidden_size % 32U)
            throw std::invalid_argument("hc count 2..8, rank 1..512, hidden % 32");
    }, miss, "hc-parallel");
    c.hyper_typed = c.hyper_parallel && detail::admits([&] {
        std::uint32_t downs = 0;
        for (const auto& t : manifest.tensors) {
            if (!trunk(t)) continue;
            if (detail::hc_tensor(t.name, "down")) {
                ++downs;
                if (t.ggml_type != 8U) throw std::invalid_argument("hc down " + t.name + " is not Q8_0");
            }
            if (detail::hc_tensor(t.name, "inject") && t.ggml_type != 0U && !(ext.hc_q8_inject && t.ggml_type == 8U))
                throw std::invalid_argument("hc inject " + t.name + (ext.hc_q8_inject ? " is not F32 or Q8_0" : " is not F32"));
        }
        if (downs == 0) throw std::invalid_argument("no hc down tensor");
    }, miss, "hc-typed");
    c.hyper_q8_output = c.hyper_typed && detail::admits([&] {
        if (model.hc_lowrank % 32U) throw std::invalid_argument("hc rank % 32");
        for (const auto& t : manifest.tensors)
            if (trunk(t) && detail::hc_tensor(t.name, "up") && t.ggml_type != 8U)
                throw std::invalid_argument("hc up " + t.name + " is not Q8_0");
    }, miss, "hc-q8-output");
    c.hyper_lane_chain = c.hyper_q8_output && detail::admits([&] {
        HipModelResidencyPolicy policy;  // registered file mapping: the only residency the automatic profile admits
        (void)lane_chain_hyper_output_steps(model, manifest, policy);
    }, miss, "hc-lane-chain");
    c.hyper_lane_projection = ext.hc_lane_projection && c.hyper_typed && detail::admits([&] {
        if ((model.hidden_size * model.hc_count) % 256U) throw std::invalid_argument("hc width % 256");
    }, miss, "hc-lane-proj");
    c.moe_wave_rows = ext.moe_wave_rows && detail::admits([&] {
        std::uint32_t gate = 0, up = 0, down = 0, layers = 0;
        for (const auto& t : manifest.tensors) {
            if (!trunk(t)) continue;
            if (t.name.ends_with(".ffn_gate_exps.weight")) {
                gate |= 1U << (t.ggml_type & 31U);
                ++layers;
            } else if (t.name.ends_with(".ffn_up_exps.weight")) up |= 1U << (t.ggml_type & 31U);
            else if (t.name.ends_with(".ffn_down_exps.weight")) down |= 1U << (t.ggml_type & 31U);
        }
        if (layers == 0U) throw std::invalid_argument("no separate routed gate/up tensors");
        if (!moe_wave_rows_kinds(gate, up, down)) throw std::invalid_argument("routed kinds outside the wave set");
    }, miss, "moe-wave-rows");
    // Router: parallel bounds (E <= 512, K <= 16), then the wave contract.
    c.router_parallel = detail::admits([&] {
        if (model.num_experts == 0 || model.num_experts > 512 || model.num_experts_per_token == 0 ||
            model.num_experts_per_token > 16 || model.num_experts_per_token > model.num_experts)
            throw std::invalid_argument("parallel router E 1..512, K 1..16");
    }, miss, "router-parallel");
    c.router_wave = c.router_parallel && detail::admits([&] {
        validate_wave_router_model_inputs(info);
        validate_wave_router_manifest(manifest);
        validate_wave_router_selection_contract(model.num_experts, model.num_experts_per_token, true, false);
    }, miss, "router-wave");
    // Q8 projection views: the startup admissions of hip_decode_token_main (single Q8_0 head; >= 1 Q8_0 GDN input).
    c.lm_head_q8 = detail::admits([&] {
        std::uint32_t heads = 0;
        for (const auto& t : manifest.tensors) {
            if (t.role != TensorRole::output_head) continue;
            ++heads;
            if (t.ggml_type != 8U || model.hidden_size % 32U) throw std::invalid_argument("output head is not aligned Q8_0");
        }
        if (heads != 1U) throw std::invalid_argument("not exactly one output head");
    }, miss, "head-q8");
    c.lm_head_wave8 = c.lm_head_q8 && detail::admits([&] {
        (void)q8_projection_organization::build_manifest_plan(model, manifest, true, false, false, false);
    }, miss, "head-wave8");
    c.gdn_input_q8 = detail::admits([&] {
        if (model.full_attention_interval == 0U || model.hidden_size % 32U)
            throw std::invalid_argument("GDN interval / hidden alignment");
        for (const auto& t : manifest.tensors)
            if (t.role == TensorRole::attention_projection && t.layer && trunk(t) &&
                ((*t.layer + 1U) % model.full_attention_interval) != 0U && t.ggml_type == 8U &&
                (t.name.ends_with(".attn_qkv.weight") || t.name.ends_with(".attn_gate.weight")))
                return;
        throw std::invalid_argument("no Q8_0 GDN input projection");
    }, miss, "gdn-in-q8");
    c.gdn_input_wave8 = c.gdn_input_q8 && detail::admits([&] {
        (void)q8_projection_organization::build_manifest_plan(model, manifest, false, true, false, false);
    }, miss, "gdn-in-wave8");
    c.gdn_output_q8 = detail::admits([&] { validate_virtual_q8_gdn_output_manifest(model, manifest); },
        miss, "gdn-out-q8");
    c.gdn_output_wave8 = c.gdn_output_q8 && detail::admits([&] {
        (void)q8_projection_organization::build_manifest_plan(model, manifest, false, false, true, false);
    }, miss, "gdn-out-wave8");
    c.qsa_input_prefetch = detail::admits([&] { (void)qsa_input_prefetch::build_plan(model, manifest); },
        miss, "qsa-in-prefetch");
    c.qsa_output_wave8 = detail::admits([&] {
        (void)q8_projection_organization::build_manifest_plan(model, manifest, false, false, false, true);
    }, miss, "qsa-out-wave8");
    c.shared_expert_prefetch = detail::admits([&] { (void)shared_expert_prefetch::build_plan(model, manifest); },
        miss, "shared-prefetch");
    // A8 routed identity: the runtime's own classification (paired Q4_K/Q5_K gate/up, >= 1 Q4_K layer, H/I/E/K
    // envelope), then the grouped Q5_1 down needs >= 1 Q4_K layer with Q5_1 down and the slot-parallel admission.
    if (has_a8_runtime) {
        std::string a8_miss;
        moe_q4k_a8::RuntimeLayerClassification layers;
        c.a8_gate_up = detail::admits([&] { layers = moe_q4k_a8::classify_runtime_manifest(model, manifest); },
            a8_miss, "a8-gate-up");
        c.a8_q51_down = c.a8_gate_up && detail::admits([&] {
            if (layers.q4k_with_q51_down_layers.empty()) throw std::invalid_argument("no Q4_K layer with Q5_1 down");
            moe_q4k_a8::validate_slot_parallel_manifest(model, layers, true);
        }, a8_miss, "a8-q51-down");
        if (miss.empty()) miss = a8_miss;
    } else if (miss.empty()) {
        miss = "a8-gate-up: build lacks the Q4K A8 runtime";
    }
    return c;
}

[[nodiscard]] inline std::string receipt(Mode mode, const Capability& c) {
    char digest[16];
    static constexpr char hex[] = "0123456789abcdef";
    const auto d = c.digest();
    for (int i = 0; i < 8; ++i) digest[i] = hex[(d >> (28 - 4 * i)) & 0xFU];
    digest[8] = '\0';
    return "qwen lever capability: " + std::string(mode_name(mode)) + " digest " + digest + " admitted " +
        c.admitted_list() + " missing " + (c.first_missing.empty() ? std::string("none") : c.first_missing);
}

} // namespace strix::qwen_lever

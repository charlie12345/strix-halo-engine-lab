#pragma once
// Hy4-flash binding of the shared rot-lut family contract (strix/weight/rot_lut_family.hpp): the tensor naming map
// and the stage forms of this engine. Everything else (the switch, the pack admission, the tier gate, the checks of
// every entry, the declines) is the shared binding. Host-only.
//
// Naming map (GGUF names of the pack this engine loads):
//   head    output.weight
//   dense   blk.L.attn_output.weight, blk.L.ffn_{gate,up,down}.weight, the shared expert blk.L.ffn_{gate,up,down}_shexp.weight
//           and the latent projections blk.L.ffn_routed_{down,up}.weight
//   moe     the routed banks blk.L.ffn_{gate,up,down}_exps.weight (whole, or BANK#EXPERT entries)
// Stage forms: head. The HIP forward of a rank that holds the head evaluates its decode head (step, verify rows, the
// prompt's last row) from the pack's output.weight matrix through the shared launcher (strix/hip_rot_lut_family.hpp
// project_rows; no kernel of its own), one node and the layer split; tensor-parallel ranks refuse a pack that covers
// the head. Draft: explicit opt-in only (STRIX_ROT_LUT_PACK, tier-gated by the pack's first gate), no device receipt
// or gate yet. The dense and routed classes keep their own images (their launches fuse the BF16 store and A8
// producer epilogues, which the shared launcher has no trait for): a bound pack records them as declines.
#include "strix/family_unbound_levers.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::hy4 {

namespace rot_lut_family = ::strix::weight::rot_lut::family;

inline constexpr std::string_view kRotLutFamily = "hy4-flash";
inline constexpr unsigned kRotLutStageForms = rot_lut_family::stage_bit(rot_lut_family::Stage::head);

[[nodiscard]] inline std::optional<rot_lut_family::Stage> rot_lut_stage(std::string_view tensor) {
    using rot_lut_family::Stage;
    if (tensor == "output.weight") return Stage::head;
    if (!tensor.starts_with("blk.")) return std::nullopt;
    const auto dot = tensor.find('.', 4U);
    if (dot == std::string_view::npos || dot == 4U) return std::nullopt;
    for (const char c : tensor.substr(4U, dot - 4U))
        if (c < '0' || c > '9') return std::nullopt;
    const auto leaf = tensor.substr(dot + 1U);
    for (const std::string_view bank : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
        if (leaf == bank) return Stage::moe;
    for (const std::string_view dense : {"attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
             "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_routed_down.weight",
             "ffn_routed_up.weight"})
        if (leaf == dense) return Stage::dense;
    return std::nullopt;
}

[[nodiscard]] inline rot_lut_family::Request rot_lut_request(::strix::profile::Name tier, std::string pack) {
    rot_lut_family::Request request;
    request.family = kRotLutFamily;
    request.pack = std::move(pack);
    request.tier = tier;
    request.stage_forms = kRotLutStageForms;
    request.classify = rot_lut_stage;
    return request;
}

// The launch-time binding for the GGUF parts this engine loads. Off (nothing read) unless STRIX_ROT_LUT_PACK is set;
// an off spelling (`0` / `off` / ...) is off as well. A pack is coded from one checkpoint file: a named pack on a
// split GGUF is refused by name, and `auto` on a split GGUF binds nothing (discovery never refuses a start: one
// strix-decline/v1 record under FAST / TURBO, nothing on a tier discovery does not look at).
[[nodiscard]] inline rot_lut_family::Binding bind_rot_lut_pack(std::span<const std::filesystem::path> parts,
    ::strix::profile::Name tier, std::ostream& log, const std::string& pack = rot_lut_family::pack_from_environment()) {
    if (pack.empty() || rot_lut_family::pack_switch_off(pack)) return {};
    if (parts.size() != 1U && rot_lut_family::pack_switch_auto(pack)) {
        if (tier == ::strix::profile::Name::fast || tier == ::strix::profile::Name::turbo)
            ::strix::profile::record_decline({std::string(rot_lut_family::kPackEnv), std::string(rot_lut_family::kAutoPack),
                "incumbent", ::strix::profile::DeclineOrigin::load, {},
                "sibling discovery binds one checkpoint file; " + std::string(kRotLutFamily) + " was given " +
                    std::to_string(parts.size()) + " GGUF parts"}, log);
        return {};
    }
    if (parts.size() != 1U)
        throw std::invalid_argument(std::string(rot_lut_family::kPackEnv) + ": a rot-lut pack binds one checkpoint file; " +
                                    std::string(kRotLutFamily) + " was given " + std::to_string(parts.size()) + " GGUF parts");
    auto binding = rot_lut_family::bind_pack(rot_lut_request(tier, pack), parts.front().string(), log);
    log << binding.receipt(kRotLutFamily) << '\n';
    return binding;
}

// The binding a forward consumes (ForwardOptions::rot_lut): null when the switch is unset, so nothing is read and the
// forward is the incumbent one.
[[nodiscard]] inline std::shared_ptr<const rot_lut_family::Binding> forward_rot_lut_pack(
    std::span<const std::filesystem::path> parts, ::strix::profile::Name tier, std::ostream& log,
    const std::string& pack = rot_lut_family::pack_from_environment()) {
    auto binding = bind_rot_lut_pack(parts, tier, log, pack);
    if (!binding.enabled()) return nullptr;
    return std::make_shared<const rot_lut_family::Binding>(std::move(binding));
}
// What a consumed pack adds to an execution identity (replica admission, pair agreement): empty when no stage reads it.
[[nodiscard]] inline std::string rot_lut_route(const rot_lut_family::Binding* binding) {
    if (binding == nullptr || !binding->consumes(rot_lut_family::Stage::head)) return {};
    return "|rot-lut-head=" + binding->summary.tag;
}

// The shared multipliers this engine has no binding for (strix/family_unbound_levers.hpp): a bound
// STRIX_PAGED_KV_MODE is refused by name (the forward reads its contiguous KV); STRIX_BLOCK_DRAFT_BURST and
// STRIX_PAGED_TRIGRAM_LOOKUP are recorded as declines (no arm of this engine's speculation takes the shared gear or
// the paged lookup stream). The rot-lut pack is this file's own binding. Unset: nothing happens.
inline constexpr ::strix::family_unbound::Route kUnboundLevers{kRotLutFamily, "rank forward", false, true, false, false, nullptr};
inline void require_unbound_levers(::strix::profile::Name tier, std::ostream& log,
    const ::strix::family_unbound::Lookup& env = ::strix::family_unbound::process_env()) {
    ::strix::family_unbound::require(kUnboundLevers, env, tier, false, log);
}

}  // namespace strix::hy4

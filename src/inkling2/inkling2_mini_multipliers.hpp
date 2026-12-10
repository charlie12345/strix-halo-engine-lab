#pragma once
// Inkling 2 Mini binding of the shared engine multipliers: the paged KV switch, the draft multipliers (burst gear and
// paged lookup) and the rot-lut family pack. This file holds only what is this model's: its route names, its context
// and drafter block, and its tensor naming map. The switches, tier gates, declines and every mechanism are the shared
// owners' (strix/paged_levers.hpp, strix/spec/draft/draft_multipliers.hpp, strix/weight/rot_lut_family.hpp).
// Host-only: no device type, so the command line, the server and the host tests bind the same code.
//
// All of it is opt-in and default off: with the switches unset no object is built and the engine is the incumbent
// path, byte for byte.
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/paged_levers.hpp"
#include "strix/spec/draft/draft_multipliers.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>

namespace strix::inkling2 {

inline constexpr std::string_view kMiniMultiplierFamily = model_data::inkling2_mini::name;
// Checkpoint names of the target text weights (inkling2_mini_checkpoint.hpp kMiniTextTensorPrefix).
inline constexpr std::string_view kMiniRotLutTensorPrefix = "model.llm.";

// ---- paged KV -----------------------------------------------------------------------------------------------------------
// The resident decoder's attention launchers read its contiguous KV (and its own STRIX_INK_KV_PAGED slot pages); none
// reads the 64-token block-tiled pages of the shared pool yet, so a bound STRIX_PAGED_KV_MODE is refused by name.
inline constexpr paged_levers::FamilyRoute kMiniPagedKvRoute{"inkling2-mini resident decode", false};

// Launch-time check of STRIX_PAGED_KV_MODE for this engine: the form to bind (off when unset), else the named refusal.
inline session::paged_kv::ModePolicy mini_require_paged_kv(profile::Name tier,
    const paged_levers::KvPolicy& policy = paged_levers::kv_policy()) {
    return paged_levers::require_family_kv(policy, tier, false, kMiniPagedKvRoute);
}

// ---- draft multipliers --------------------------------------------------------------------------------------------------
// `drafter_block`: rows of the bound block drafter (inkling2-mini-dflash2), 0 when only the sidecar is bound.
[[nodiscard]] inline spec::multipliers::Request mini_multiplier_request(profile::Name tier, std::string_view route,
    std::uint32_t drafter_block, std::uint32_t context_tokens, std::uint32_t verify_rows, bool greedy = true) {
    spec::multipliers::Request request;
    request.family = kMiniMultiplierFamily;
    request.route = route;
    request.tier = tier;
    request.greedy = greedy;
    request.drafter_block = drafter_block;
    request.context_tokens = context_tokens;
    request.verify_rows = verify_rows;
    return request.with_environment();
}

// ---- rot-lut pack -------------------------------------------------------------------------------------------------------
// Naming map:
//   head    model.llm.unembed.weight
//   dense   model.llm.layers.L.attn.{wq_du,wk_dv,wv_dv,wo_ud}.weight
//   moe     the expert slabs model.llm.layers.L.mlp.experts.{w13_weight,w2_weight} (whole, or BANK#EXPERT entries)
// Stage forms: none yet. The resident forward evaluates these stages from its own images; a bound pack is verified
// and every stage class is recorded as a decline until a stage binds the shared launcher
// (strix/hip_rot_lut_family.hpp) with its device receipt and gate.
inline constexpr unsigned kMiniRotLutStageForms = 0U;

[[nodiscard]] inline std::optional<weight::rot_lut::family::Stage> mini_rot_lut_stage(std::string_view tensor) {
    using weight::rot_lut::family::Stage;
    if (!tensor.starts_with(kMiniRotLutTensorPrefix)) return std::nullopt;
    tensor.remove_prefix(kMiniRotLutTensorPrefix.size());
    if (tensor == "unembed.weight") return Stage::head;
    if (!tensor.starts_with("layers.")) return std::nullopt;
    const auto dot = tensor.find('.', 7U);
    if (dot == std::string_view::npos || dot == 7U) return std::nullopt;
    for (const char c : tensor.substr(7U, dot - 7U))
        if (c < '0' || c > '9') return std::nullopt;
    const auto leaf = tensor.substr(dot + 1U);
    for (const std::string_view slab : {"mlp.experts.w13_weight", "mlp.experts.w2_weight"})
        if (leaf == slab) return Stage::moe;
    for (const std::string_view dense : {"attn.wq_du.weight", "attn.wk_dv.weight", "attn.wv_dv.weight", "attn.wo_ud.weight"})
        if (leaf == dense) return Stage::dense;
    return std::nullopt;
}

[[nodiscard]] inline weight::rot_lut::family::Request mini_rot_lut_request(profile::Name tier, std::string pack) {
    weight::rot_lut::family::Request request;
    request.family = kMiniMultiplierFamily;
    request.pack = std::move(pack);
    request.tier = tier;
    request.stage_forms = kMiniRotLutStageForms;
    request.classify = mini_rot_lut_stage;
    return request;
}

// The launch-time binding for the checkpoint this engine loads. Off (nothing read) unless STRIX_ROT_LUT_PACK is set.
[[nodiscard]] inline weight::rot_lut::family::Binding mini_bind_rot_lut_pack(const std::filesystem::path& checkpoint,
    profile::Name tier, std::ostream& log,
    const std::string& pack = weight::rot_lut::family::pack_from_environment()) {
    if (pack.empty()) return {};
    auto binding = weight::rot_lut::family::bind_pack(mini_rot_lut_request(tier, pack), checkpoint.string(), log);
    log << binding.receipt(kMiniMultiplierFamily) << '\n';
    return binding;
}

}  // namespace strix::inkling2

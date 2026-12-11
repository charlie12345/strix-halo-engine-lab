#pragma once
// Inkling 2 Mini binding of the shared engine multipliers: the paged KV switch, the draft multipliers (burst gear and
// paged lookup), the rot-lut family pack and the block drafter's bindings (its rot-lut images and shortlist head).
// This file holds only what is this model's: its route names, its context and drafter block, its tensor naming map
// and its policy rows. The switches, tier gates, declines and every mechanism are the shared owners'
// (strix/paged_levers.hpp, strix/spec/draft/draft_multipliers.hpp, strix/weight/rot_lut_family.hpp,
// spec/lane/resident_draft_binding.hpp, serve/resident_rot_lut_head.hpp).
// Host-only: no device type, so the command line, the server and the host tests bind the same code.
//
// The switches are opt-in and default off: with them unset no object is built and the engine is the incumbent path,
// byte for byte. The block drafter's defaults (a rot-lut pack discovered beside the drafter, the shortlist head) apply
// under FAST / TURBO on HIP only, each with its off switch; they change proposals, never a target id.
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/paged_levers.hpp"
#include "strix/spec/dflash/rot_lut_pack_option.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"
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
// Stage forms. HIP: the vocabulary head. The resident decoder evaluates every head projection (prompt, decode, verify
// windows, cohort lanes, the raw rows a block drafter scores) from the pack's head through the shared device half
// (strix/hip_rot_lut_family.hpp, bound by serve/resident_rot_lut_head.hpp) on the command line and the server alike.
// The dense attention projections and the routed expert slabs keep the incumbent weights and are recorded as declines:
// the resident forward launches them inside its fused attention and grouped-MoE families (several projections per
// launch, BF16-rounded stores, the [gate | up] slab of w13 read by one expert kernel), and the shared rot-lut device
// API has one-matrix FP32 launches only, so binding them needs a trait of those families, not a second launch here.
// CUDA: no form (the shared rot-lut launcher is the HIP backend's).
inline constexpr unsigned kMiniRotLutStageForms =
    weight::rot_lut::family::stage_bit(weight::rot_lut::family::Stage::head);
[[nodiscard]] constexpr unsigned mini_rot_lut_stage_forms(bool hip) noexcept { return hip ? kMiniRotLutStageForms : 0U; }
// Checkpoint name of the head matrix the head form evaluates.
inline constexpr std::string_view kMiniRotLutHeadTensor = "model.llm.unembed.weight";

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

// `hip`: the build's backend (the stage forms are the HIP forward's).
[[nodiscard]] inline weight::rot_lut::family::Request mini_rot_lut_request(profile::Name tier, std::string pack,
                                                                           bool hip = true) {
    weight::rot_lut::family::Request request;
    request.family = kMiniMultiplierFamily;
    request.pack = std::move(pack);
    request.tier = tier;
    request.stage_forms = mini_rot_lut_stage_forms(hip);
    request.classify = mini_rot_lut_stage;
    return request;
}

// The launch-time binding for the checkpoint this engine loads. Off (nothing read) unless STRIX_ROT_LUT_PACK is set.
// The command line and the server call it once per load and hand the result to the decoder they build
// (serve::bind_resident_rot_lut_head on HIP).
[[nodiscard]] inline weight::rot_lut::family::Binding mini_bind_rot_lut_pack(const std::filesystem::path& checkpoint,
    profile::Name tier, std::ostream& log, bool hip,
    const std::string& pack = weight::rot_lut::family::pack_from_environment()) {
    if (pack.empty()) return {};
    auto binding = weight::rot_lut::family::bind_pack(mini_rot_lut_request(tier, pack, hip), checkpoint.string(), log);
    log << binding.receipt(kMiniMultiplierFamily) << '\n';
    return binding;
}

// ---- block drafter bindings ---------------------------------------------------------------------------------------------
// The model's shortlist head rows ([drafter.policy.block_shortlist]); the head vocabulary is the decoder's.
struct MiniShortlistPolicy {
    spec::dflash::shortlist::Geometry geometry{};
    spec::dflash::shortlist::PressureConfig pressure{};
    bool default_on = false;
};
[[nodiscard]] constexpr MiniShortlistPolicy mini_shortlist_policy() noexcept {
    namespace policy = model_data::inkling2_mini::drafter::policy::block_shortlist;
    MiniShortlistPolicy out;
    out.geometry.vocab = static_cast<std::uint32_t>(model_data::inkling2_mini::dims::vocab_out);
    out.geometry.static_rows = static_cast<std::uint32_t>(policy::static_rows);
    out.geometry.dynamic_rows = static_cast<std::uint32_t>(policy::dynamic_rows);
    out.geometry.control[0] = {static_cast<std::uint32_t>(policy::control_begin),
                               static_cast<std::uint32_t>(policy::control_end)};
    out.geometry.control_ranges = 1U;
    out.pressure = {static_cast<unsigned>(policy::miss_window), static_cast<unsigned>(policy::miss_trigger)};
    out.default_on = policy::default_on;
    return out;
}
static_assert(mini_shortlist_policy().geometry.valid(), "the Inkling 2 Mini shortlist rows cover its head vocabulary");

}  // namespace strix::inkling2

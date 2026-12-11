#pragma once
// ERNIE binding of the shared rot-lut family contract (strix/weight/rot_lut_family.hpp): the tensor naming map and the
// stage forms of this engine. Everything else (the switch, the pack admission, the tier gate, the checks of every
// entry, the declines) is the shared binding. Host-only.
//
// Naming map: the checkpoint schema (strix/ernie/inventory.hpp) classifies every tensor by module, so the map is
//   head    Module::lm_head, the vocabulary matrix only (its multimax parameters are not matrices)
//   dense   Module::dense_mlp and Module::shared_expert
//   moe     Module::routed_expert (one tensor per expert and projection in this checkpoint)
// Stage forms: head. The vocabulary projection of every head launch evaluates the pack entry through the shared device
// binding (strix/hip_rot_lut_family.hpp project_rows; ernie/hip/rot_lut_device.hpp) on the ranks that own the whole
// head. dense and moe have no form: a bound pack is verified and those classes are recorded as declines (the dense
// rows need a BF16 store epilogue on the family launch, the routed bank a routed launch). The head form compiles on the
// device target; its device receipt and gate v2 verdict are pending, and nothing runs unless STRIX_ROT_LUT_PACK is set.
#include "strix/ernie/inventory.hpp"
#include "strix/family_unbound_levers.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>

namespace strix::ernie {

namespace rot_lut_family = ::strix::weight::rot_lut::family;

inline constexpr std::string_view kRotLutFamily = "ernie";
inline constexpr unsigned kRotLutStageForms = rot_lut_family::stage_bit(rot_lut_family::Stage::head);

[[nodiscard]] inline std::optional<rot_lut_family::Stage> rot_lut_stage(const Inventory& schema, std::string_view tensor) {
    using rot_lut_family::Stage;
    const auto found = schema.tensors.find(tensor);
    if (found == schema.tensors.end()) return std::nullopt;
    const auto& entry = found->second;
    // Matrices only: the scale planes of a matrix share its module and are not evaluated on their own.
    if (entry.drafter || entry.shape.size() != 2U || entry.shape[1] == 0U) return std::nullopt;
    const bool codes = entry.wire_dtype == "BF16" || entry.wire_dtype == "F8_E4M3" || entry.wire_dtype == "I8";
    if (!codes) return std::nullopt;
    switch (entry.module) {
        case Module::lm_head: return Stage::head;
        case Module::dense_mlp:
        case Module::shared_expert: return Stage::dense;
        case Module::routed_expert: return Stage::moe;
        default: return std::nullopt;
    }
}

[[nodiscard]] inline rot_lut_family::Request rot_lut_request(profile::Name tier, std::string pack) {
    rot_lut_family::Request request;
    request.family = kRotLutFamily;
    request.pack = std::move(pack);
    request.tier = tier;
    request.stage_forms = kRotLutStageForms;
    request.classify = [schema = std::make_shared<const Inventory>(checkpoint_schema_inventory())](std::string_view tensor) {
        return rot_lut_stage(*schema, tensor);
    };
    return request;
}

// The launch-time binding for the checkpoint directory this engine loads. Off (nothing read) unless STRIX_ROT_LUT_PACK
// is set.
[[nodiscard]] inline rot_lut_family::Binding bind_rot_lut_pack(const std::filesystem::path& checkpoint, profile::Name tier,
    std::ostream& log, const std::string& pack = rot_lut_family::pack_from_environment()) {
    if (pack.empty()) return {};
    auto binding = rot_lut_family::bind_pack(rot_lut_request(tier, pack), checkpoint.string(), log);
    log << binding.receipt(kRotLutFamily) << '\n';
    return binding;
}

// The shared multipliers this engine has no binding for (strix/family_unbound_levers.hpp): a bound
// STRIX_PAGED_KV_MODE is refused by name (the forward reads its contiguous KV); STRIX_BLOCK_DRAFT_BURST and
// STRIX_PAGED_TRIGRAM_LOOKUP are recorded as declines (this engine's --draft arms are its own). The rot-lut pack is
// this file's own binding. Unset: nothing happens.
inline constexpr ::strix::family_unbound::Route kUnboundLevers{kRotLutFamily, "rank forward", false, true, false, false, nullptr};
inline void require_unbound_levers(profile::Name tier, std::ostream& log,
    const ::strix::family_unbound::Lookup& env = ::strix::family_unbound::process_env()) {
    ::strix::family_unbound::require(kUnboundLevers, env, tier, false, log);
}

}  // namespace strix::ernie

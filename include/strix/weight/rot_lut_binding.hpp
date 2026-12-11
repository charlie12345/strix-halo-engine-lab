#pragma once
// Binding plan of a rot-lut pack (strix/weight/rot_lut_pack.hpp) against the matrices of a model: which tier may run
// the pack, which pack entry replaces which model matrix, and what the replacement costs. Host side, any model and
// backend; a family adapter supplies the model's matrices (name, site, shape) and a backend uploads what the plan lists.
//
// Tier. The pack states the gate it has to pass first (PackSummary::first_gate): a pack of 6-bit entries only is a
// FAST candidate, a pack holding any 4-bit entry a TURBO candidate. EXACT is the bitwise reference and admits no pack.
// Tiers are nested, so TURBO admits both kinds. The admission is about eligibility only: a pack that is eligible for a
// tier is still an opt-in arm until its gate verdict and a measured gain exist (AGENTS.md "Performance tiers").
//
// Names. A dense matrix, a vocabulary head and a shared-expert matrix are stored under the model's tensor name. A
// routed bank of E experts is stored as E entries named BANK#EXPERT (weight::packed_expert_name), each one matrix of
// the expert's shape with its own level table. A bank binds only when every expert is present, in one bit width.
//
// Partial packs. A model matrix the pack does not name is not in the plan and keeps its incumbent storage. A pack
// entry the model does not have, a shape that differs, an incomplete bank or an incomplete routed group
// (gate / up / down of one layer) is an error: a pack is never bound in a form its builder did not describe.
// Home: shared (backend-neutral binding).
#include "strix/weight/rot_lut_pack.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::weight::rot_lut {

enum class Tier : std::uint8_t { exact, fast, turbo };
[[nodiscard]] constexpr std::string_view tier_name(Tier tier) noexcept {
    return tier == Tier::exact ? "exact" : tier == Tier::fast ? "fast" : "turbo";
}
// Empty when a pack with this summary may bind under `tier`, otherwise the reason it may not.
[[nodiscard]] std::string tier_refusal(Tier tier, const PackSummary& summary);

// Where a model matrix is evaluated. The routed sites form one group per layer and bind together.
enum class Site : std::uint8_t { dense, head, shared_expert, routed_gate, routed_up, routed_down };
inline constexpr std::size_t kSites = 6U;
[[nodiscard]] constexpr std::string_view site_name(Site site) noexcept {
    constexpr std::array<std::string_view, kSites> names{"dense", "head", "shared_expert", "routed_gate", "routed_up",
                                                         "routed_down"};
    return names[static_cast<std::size_t>(site)];
}
[[nodiscard]] constexpr bool routed(Site site) noexcept {
    return site == Site::routed_gate || site == Site::routed_up || site == Site::routed_down;
}

// One matrix of the model as its family adapter names it. rows = outputs and columns = inputs of ONE expert;
// experts = 1 for a plain matrix. `group` ties the routed banks of a layer together (empty elsewhere).
struct ModelMatrix {
    std::string name;
    Site site = Site::dense;
    std::uint64_t rows = 0, columns = 0, experts = 1;
    std::string group;
};

// BANK#EXPERT -> (BANK, EXPERT); nullopt for a name without that suffix (decimal digits only, no sign, no leading
// zero except "0" itself).
struct ExpertName {
    std::string_view bank;
    std::uint32_t expert = 0;
};
[[nodiscard]] std::optional<ExpertName> split_expert_name(std::string_view entry) noexcept;

// One model matrix the pack replaces. `entries` are the pack entry names in expert order (one for a plain matrix).
struct BoundEntry {
    std::size_t model_index = 0;
    Site site = Site::dense;
    unsigned bits = 0;
    std::uint32_t rows = 0, columns = 0, experts = 1;
    std::vector<std::string> entries;
    std::uint64_t payload_bytes = 0;  // row scales and tiles of every expert

    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return payload_bytes + std::uint64_t{experts} * 32U; }
};
struct BindingPlan {
    std::vector<BoundEntry> matrices;        // ascending model_index
    std::array<std::size_t, kSites> by_site{};
    std::uint64_t device_bytes = 0, weights = 0;

    [[nodiscard]] const BoundEntry* find(std::size_t model_index) const noexcept;
};
// Matches every pack entry to a model matrix. Index only: no payload is read.
[[nodiscard]] Status plan_binding(std::span<const LowbitPackEntry> entries, std::span<const ModelMatrix> model,
                                  BindingPlan& out);
[[nodiscard]] inline Status plan_binding(const LowbitPack& pack, std::span<const ModelMatrix> model, BindingPlan& out) {
    return plan_binding(std::span<const LowbitPackEntry>(pack.entries()), model, out);
}

// The fields of a route receipt and of the startup line: the pack tag, its full content identity (64 hex digits), the
// tier it was admitted under and what the plan binds. One JSON object, no trailing newline.
[[nodiscard]] std::string receipt_json(const PackSummary& summary, const Digest256& content_identity, Tier tier,
                                       const BindingPlan& plan);
[[nodiscard]] std::string hex(const Digest256& digest);

}  // namespace strix::weight::rot_lut

#pragma once

#include "strix/engine_profile.hpp"
#include "strix/profile/decline.hpp"

namespace strix::serve {

inline constexpr char kSp4BatchDenseIdentity[] = "sp4t-attention-cohort@1";

inline constexpr profile::Lever kSp4BatchDenseLever{
    .name = kSp4BatchDenseIdentity, .env = "STRIX_HIP_SP4_BATCH_DENSE", .option = "",
    .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .runnable = {false, true, false, true}, .target = "1", .off = "0",
    .source = "explicit HIP FAST/TURBO candidate for live cohorts with resident SP4 attention weights",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", kSp4BatchDenseIdentity}}},
    .omit_builtin_ladder = true,
};

// A qualification arm may bypass throughput qualification for cohort width,
// while keeping the device and position band of the pack's workload receipt.
[[nodiscard]] constexpr bool sp4_capacity_covered(std::span<const profile::LadderRow> ladder,
    std::string_view lever, std::string_view device, std::uint64_t positions) noexcept {
    return std::ranges::any_of(ladder, [&](const auto& row) {
        return row.lever == lever && row.value == "sp4t-attn" && row.phase == profile::Phase::decode &&
               row.device == device && profile::ladder_band(positions, profile::ladder_min_context(row),
                   row.max_context, 1U, row.min_lanes, row.max_lanes);
    });
}

[[nodiscard]] inline bool admit_resident_sp4_capacity(profile::Entry& cell,
    std::span<const profile::LadderRow> ladder, std::string_view device, std::uint64_t positions) {
    if (cell.value != "sp4t-attn" || (cell.lever && sp4_capacity_covered(ladder, cell.lever->name, device, positions)))
        return true;
    cell.requested = cell.value;
    cell.value = "0";
    cell.status = profile::Status::off;
    cell.reason = "resident context outside the SP4 pack's qualified device and position band";
    cell.ladder.clear();
    return false;
}

[[nodiscard]] inline bool live_sp4_batch_requested(const profile::Resolution& tier, bool hip) {
    const auto* entry = tier.find(kSp4BatchDenseLever.name);
    if (!hip || (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo) ||
        !entry || entry->value == "0" || entry->value == "off") return false;
    if (entry->value != "1") throw std::invalid_argument("STRIX_HIP_SP4_BATCH_DENSE requires 1 or 0");
    return true;
}

inline void decline_live_sp4_batch(bool requested, std::ostream& out) {
    if (requested)
        profile::record_decline({kSp4BatchDenseIdentity, "1", "0", profile::DeclineOrigin::load, "decode",
            "the trial changes the resident image with live width; qualify one image over the cohort"}, out);
}

}  // namespace strix::serve

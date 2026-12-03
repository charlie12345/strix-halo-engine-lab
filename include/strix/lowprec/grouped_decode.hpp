#pragma once

#include "strix/exec/cohort_limits.hpp"
#include "strix/lowprec/capability.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <string_view>

namespace strix::lowprec {

// Packed R1 and grouped BF16 tiles have different accumulation orders. This
// candidate keeps the expert weight storage and uses the existing BF16 tile.
inline constexpr std::string_view kGroupedBf16DecodeIdentity = "grouped-bf16-expert-decode-v1";
inline constexpr std::string_view kHipGroupedBf16DecodeIdentity = "grouped-bf16-expert-decode-v2";
inline constexpr std::string_view kGroupedBf16DecodeSlotPolicy = "grouped-bf16-expert-decode-slot-policy@1";
// The first served load with a measured grouped BF16 win was C8.
inline constexpr unsigned kHipGroupedBf16MinSlots = 8U;

struct GroupedDecodeCapability {
    MatrixClass activation = MatrixClass::none;
    unsigned min_rows = 0;
    unsigned max_rows = 0;
    bool register_wmma = false;
    bool includes_verify = false;
    unsigned server_slots = 0;

    // Both HIP slot bands keep target rows out of the unified prefill program,
    // including the packed band whose target would otherwise inherit prefill arithmetic.
    [[nodiscard]] constexpr bool shares_prefill_program() const noexcept { return !includes_verify; }

    // Bind once from the configured startup cap. A lone trailing request and
    // all speculative window depths use the same target program as a full cohort.
    [[nodiscard]] constexpr GroupedDecodeCapability bind_server_slots(unsigned slots) const noexcept {
        if (!includes_verify || register_wmma) return *this;
        if (slots < kHipGroupedBf16MinSlots)
            return {.includes_verify = true, .server_slots = slots};
        return {activation, min_rows, max_rows, false, true, slots};
    }

    [[nodiscard]] constexpr bool uses_target_phase(bool decode, bool prefill) const noexcept {
        return includes_verify ? !prefill : decode;
    }

    [[nodiscard]] constexpr std::string_view identity() const noexcept {
        return includes_verify ? kHipGroupedBf16DecodeIdentity : kGroupedBf16DecodeIdentity;
    }

    [[nodiscard]] constexpr std::string_view slot_policy() const noexcept {
        return server_slots != 0U ? kGroupedBf16DecodeSlotPolicy : std::string_view("off");
    }

    [[nodiscard]] constexpr bool admits_rows(unsigned rows) const noexcept {
        return activation == MatrixClass::bf16 && rows >= min_rows && rows <= max_rows;
    }

    [[nodiscard]] constexpr bool admits(unsigned rows, weight::microscaled::MatrixFormat weights) const noexcept {
        using enum weight::microscaled::MatrixFormat;
        return admits_rows(rows) && (weights == nvfp4 || weights == mxfp8);
    }

    [[nodiscard]] constexpr bool admits_target(unsigned rows, bool decode, bool prefill) const noexcept {
        return uses_target_phase(decode, prefill) && admits_rows(rows);
    }
};

// Implementation availability. Per-profile defaults additionally require a
// model, device and workload receipt for this identity.
[[nodiscard]] constexpr GroupedDecodeCapability grouped_decode_capability(DeviceCaps caps) noexcept {
    if (!caps.supports(MatrixClass::bf16)) return {};
    if (caps.device == Device::sm_120) return {MatrixClass::bf16, 33U, exec::kCohortTableMaxRows};
    if (caps.device == Device::rdna35 || caps.device == Device::rdna3)
        return {MatrixClass::bf16, 1U, exec::kCohortTableMaxRows, false, true};
    return {};
}

// gfx1151 can also request register scheduling for the grouped BF16 target.
[[nodiscard]] constexpr GroupedDecodeCapability hip_register_decode_capability(std::string_view target) noexcept {
    const auto arch = target.substr(0, target.find(':'));
    if (arch != "gfx1151") return {};
    return {MatrixClass::bf16, 1U, exec::kCohortTableMaxRows, true, true};
}

// Block-scaled activations and MMA reductions change the decode identity,
// including with the checkpoint's original expert weights.
inline constexpr std::string_view kBlockScaledDecodeIdentity = "grouped-nvfp4-mxfp8-expert-decode-v1";

struct BlockScaledDecodeCapability {
    bool nvfp4 = false;
    bool mxfp8 = false;

    [[nodiscard]] constexpr bool admits(weight::microscaled::MatrixFormat weights) const noexcept {
        using ExpertFormat = weight::microscaled::MatrixFormat;
        return (weights == ExpertFormat::nvfp4 && nvfp4) || (weights == ExpertFormat::mxfp8 && mxfp8);
    }

    [[nodiscard]] constexpr bool available() const noexcept { return nvfp4 || mxfp8; }
};

[[nodiscard]] constexpr BlockScaledDecodeCapability block_scaled_decode_capability(DeviceCaps caps) noexcept {
    if (caps.device != Device::sm_120) return {};
    return {caps.supports(MatrixClass::nvfp4), caps.supports(MatrixClass::fp8_e4m3)};
}

} // namespace strix::lowprec

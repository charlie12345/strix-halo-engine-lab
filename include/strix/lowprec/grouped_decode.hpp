#pragma once

#include "strix/exec/cohort_limits.hpp"
#include "strix/lowprec/capability.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <string_view>

namespace strix::lowprec {

// Packed R1 and grouped BF16 tiles have different accumulation orders. This
// candidate keeps the expert weight storage and uses the existing BF16 tile.
inline constexpr std::string_view kGroupedBf16DecodeIdentity = "grouped-bf16-expert-decode-v1";

struct GroupedDecodeCapability {
    MatrixClass activation = MatrixClass::none;
    unsigned min_rows = 0;
    unsigned max_rows = 0;

    [[nodiscard]] constexpr bool admits(unsigned rows, weight::microscaled::MatrixFormat weights) const noexcept {
        using enum weight::microscaled::MatrixFormat;
        return activation == MatrixClass::bf16 && rows >= min_rows && rows <= max_rows &&
               (weights == nvfp4 || weights == mxfp8);
    }
};

// Implementation availability. Per-profile defaults additionally require a
// model, device and workload receipt for this identity.
[[nodiscard]] constexpr GroupedDecodeCapability grouped_decode_capability(DeviceCaps caps) noexcept {
    if (!caps.supports(MatrixClass::bf16)) return {};
    if (caps.device == Device::sm_120) return {MatrixClass::bf16, 33U, exec::kCohortTableMaxRows};
    if (caps.device == Device::rdna35 || caps.device == Device::rdna3)
        return {MatrixClass::bf16, 8U, exec::kCohortTableMaxRows};
    return {};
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

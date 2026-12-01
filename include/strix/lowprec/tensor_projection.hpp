#pragma once

#include "strix/lowprec/row_weight_plan.hpp"
#include "strix/lowprec/resolver.hpp"

#include <algorithm>
#include <array>
#include <string_view>
#include <stdexcept>

namespace strix::lowprec {

// The images contain weights only. Activation conversion and the FP32
// accumulator are shared across the head, attention and draft projections.
enum class TensorWeight : std::uint8_t { bf16, int8_row, e4m3_row, w6_group32, w8_group32 };
enum class TensorEpilogue : std::uint8_t { raw, bf16, bf16_softcap };

struct TensorProjectionCapability {
    std::string_view identity;
    TensorWeight weight;
    InstructionFamily family;
    unsigned k_alignment;
    bool split_k;
    bool pdl;
};

inline constexpr std::array kTensorProjectionCapabilities{
    TensorProjectionCapability{"int8-row-bf16-mma@1", TensorWeight::int8_row, InstructionFamily::nv_blackwell, 0, true, true},
    TensorProjectionCapability{"e4m3-row-bf16-mma@1", TensorWeight::e4m3_row, InstructionFamily::nv_blackwell, 0, true, true},
    TensorProjectionCapability{"int8-row-bf16-wmma@1", TensorWeight::int8_row, InstructionFamily::rdna_wmma, 32, true, false},
    TensorProjectionCapability{"q6p32-bf16-wmma@1", TensorWeight::w6_group32, InstructionFamily::rdna_wmma, 32, true, false},
    TensorProjectionCapability{"q8-0-bf16-wmma@1", TensorWeight::w8_group32, InstructionFamily::rdna_wmma, 32, true, false},
};

[[nodiscard]] constexpr const TensorProjectionCapability* tensor_projection_capability(
    TensorWeight weight, DeviceCaps device, unsigned k) noexcept {
    for (const auto& entry : kTensorProjectionCapabilities)
        if (entry.weight == weight && entry.family == device.family && device.supports(MatrixClass::bf16) &&
            k != 0U && (entry.k_alignment == 0U || k % entry.k_alignment == 0U))
            return &entry;
    return nullptr;
}

[[nodiscard]] constexpr TensorWeight tensor_weight(std::string_view name) {
    if (name == "int8-row") return TensorWeight::int8_row;
    if (name == "e4m3-row") return TensorWeight::e4m3_row;
    if (name == "w6-group32") return TensorWeight::w6_group32;
    if (name == "w8-group32") return TensorWeight::w8_group32;
    if (name == "bf16") return TensorWeight::bf16;
    throw std::invalid_argument("unknown tensor-projection format");
}

// The split geometry is a versioned part of the arithmetic. Keep K
// partitions independent of live M so a row can move between verify widths.
inline constexpr unsigned kTensorProjectionMaxRows = 64U;
[[nodiscard]] constexpr unsigned tensor_projection_splits(
    unsigned n, unsigned k, unsigned units, unsigned output_tile) noexcept {
    if (output_tile == 0U || n == 0U || k < 1024U || units == 0U) return 1U;
    const auto groups = 1U + (n - 1U) / output_tile;
    if (groups >= units) return 1U;
    const auto target = 2U * std::uint64_t{units};
    for (unsigned splits : {2U, 4U, 8U})
        if (k % (splits * 32U) == 0U &&
            (std::uint64_t{groups} * splits >= target || splits == 8U)) return splits;
    return k % 128U == 0U ? 4U : k % 64U == 0U ? 2U : 1U;
}

} // namespace strix::lowprec

#pragma once
// Plan of the fused low-rank controller tail on tensor cores (host-only; launches in controller_block_cuda.hpp)
// The narrow tail runs the operand norms and down projection in one launch, and the
// [forget, gain] gate pair, the controller values and the final norm in a second one, in place of the five launches of the
// shared tail (normalize pair, down, gate pair, controller, final norm). The plan and the admission are the shared ones
// (core/controller_block_plan.hpp); the arithmetic of every value is the arithmetic of the launch it replaces
// (dense/controller_block_body.inc).
#include "core/controller_block_plan.hpp"
#include "core/tall_bf16_plan.hpp"
#include "strix/device/decode_geometry.hpp"
#include "strix/exec/cohort_limits.hpp"

#include <algorithm>

namespace strix::cuda_core {

// The width of the tensor-core specialisation: the controller shape the shared plan is instantiated for.
inline constexpr unsigned kControllerWidth = core::controller_block::InstantiatedShape::width;
inline constexpr unsigned kControllerRegs = core::controller_block::row_regs(kControllerWidth);
static_assert(kControllerRegs != 0U && kControllerRegs * core::controller_block::kThreads == kControllerWidth);
// The readout is a separate launch on this backend.
[[nodiscard]] inline bool controller_block_admits(const core::controller_block::Args& a) noexcept {
    return a.message != nullptr && a.bank0 == nullptr &&
           a.bank1 == nullptr && core::controller_block::admits(a);
}

// The wide tail uses the existing scratch allocation. The controlled plane first
// holds the two packed BF16 operand rows, then the blend. The unused readout
// plane holds the FP32 Split-K partials and the latent plane holds the BF16 result.
inline constexpr unsigned kControllerWideMaxRows = 128U;
inline constexpr unsigned kControllerRowsPerTile = 8U;
inline constexpr unsigned kControllerDownSplits = core::tall::Bf16ExactPlan::segments;
inline constexpr unsigned kControllerDownChunk = core::tall::Bf16ExactPlan::blocks_per_group *
    core::tall::Bf16ExactPlan::block_k;
inline constexpr unsigned kControllerDownStride = kControllerDownSplits * kControllerDownChunk;
static_assert(2U * kControllerWidth % kControllerDownChunk == 0U);
static_assert(kControllerDownSplits * core::controller_block::kRank <= kControllerWidth);

[[nodiscard]] inline bool controller_block_wide_admits(const core::controller_block::Args& a) noexcept {
    return a.message != nullptr && a.rows > core::controller_block::kMaxRows &&
           core::controller_block::admits(a, exec::kWideVerifyMaxRows);
}

// A panel uses the same row-local reductions and scratch layout as M128.
[[nodiscard]] inline core::controller_block::Args controller_block_panel(
    const core::controller_block::Args& args, unsigned first) noexcept {
    auto panel = args;
    panel.rows = std::min(kControllerWideMaxRows, args.rows - first);
    const auto offset = std::size_t{first} * args.width;
    panel.raw += offset;
    panel.message += offset;
    panel.output += offset;
    panel.scratch += core::controller_block::scratch_elements_for(first, args.width);
    panel.scratch_elements = core::controller_block::scratch_elements_for(panel.rows, args.width);
    return panel;
}

[[nodiscard]] inline bool controller_block_admits(const core::controller_block::Args& a, bool wide) noexcept {
    return wide ? controller_block_wide_admits(a) : controller_block_admits(a);
}

// One block per eight latents of the down projection; one block per eight 16-output tiles of the gate pair.
inline constexpr unsigned kControllerDownBlocks = core::controller_block::kRank / 8U;
inline constexpr unsigned kControllerGateTile = 16U;
[[nodiscard]] constexpr unsigned controller_gate_blocks(unsigned width) noexcept {
    return width / (8U * kControllerGateTile);
}

[[nodiscard]] constexpr device::LaunchGeometry controller_down_geometry(unsigned rows = 1U) noexcept {
    return device::decode_geometry::row_groups(kControllerDownBlocks, rows, core::controller_block::kThreads);
}
[[nodiscard]] constexpr device::LaunchGeometry controller_gate_geometry(unsigned width, unsigned rows = 1U) noexcept {
    return device::decode_geometry::row_groups(controller_gate_blocks(width), rows, core::controller_block::kThreads);
}

}  // namespace strix::cuda_core

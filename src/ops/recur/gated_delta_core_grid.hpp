#pragma once
// Grid admission of the fused recurrence core (conv + recurrence + gated norm in one launch per value head half).
//
// The core launches two blocks per value head. A block takes an arrival ticket, which names its head and half, and the
// only thing it ever waits for is the other half of the same head (the per-chunk norm exchange and its ring flow
// control). Tickets are issued in arrival order, so the two halves of a head are consecutive arrivals.
//
// Whole-grid admission (the incumbent): every block of the launch is co-resident, capacity >= blocks.
//
// Pairwise admission (opt-in): the grid may exceed the co-resident capacity on a plain launch. Deadlock freedom then
// rests on three facts, all of the kernel's ticket protocol and none of the device:
//   - a started block stays resident until it returns, so a block whose partner has started always makes progress;
//   - tickets are consecutive, so at most one resident block (the last odd arrival) has a partner that has not started;
//   - the grid is even and at least two blocks fit, so every other resident block belongs to a complete pair, those
//     pairs finish, their slots free, and the pending partner is dispatched.
// A cooperative launch keeps whole-grid admission: its launch contract is co-residency of the grid. Values, per-row
// arithmetic, norm order and stores are those of the same kernel either way; only how many heads run at once changes.
#include <cstdint>

namespace strix::ops::recur::gdn_core {

enum class CoreGrid : std::uint8_t {
    declined = 0,   // the unfused row kernels run
    whole = 1,      // every block co-resident
    pairwise = 2,   // more blocks than fit at once; each pair needs only its partner
};

// capacity: co-resident blocks of this kernel form on the device (units x blocks per unit, 0 when unknown).
// blocks: the launch grid (two per value head). cooperative: the launch call requires whole-grid residency.
// pairwise: the opt-in request.
[[nodiscard]] constexpr CoreGrid core_grid(std::uint64_t capacity, std::uint32_t blocks, bool cooperative,
                                           bool pairwise) noexcept {
    if (blocks == 0U || capacity == 0U) return CoreGrid::declined;
    if (capacity >= blocks) return CoreGrid::whole;
    if (pairwise && !cooperative && capacity >= 2U && blocks % 2U == 0U) return CoreGrid::pairwise;
    return CoreGrid::declined;
}

[[nodiscard]] constexpr bool core_grid_admitted(std::uint64_t capacity, std::uint32_t blocks, bool cooperative,
                                                bool pairwise) noexcept {
    return core_grid(capacity, blocks, cooperative, pairwise) != CoreGrid::declined;
}

// Complete pairs that run at once under an admission (0 when declined): the recurrence of the remaining heads starts
// as slots free, so a launch of H heads takes about ceil(H / pairs) scans instead of one.
[[nodiscard]] constexpr std::uint64_t core_grid_concurrent_pairs(std::uint64_t capacity, std::uint32_t blocks,
                                                                 bool cooperative, bool pairwise) noexcept {
    switch (core_grid(capacity, blocks, cooperative, pairwise)) {
    case CoreGrid::whole: return blocks / 2U;
    case CoreGrid::pairwise: return capacity / 2U;
    case CoreGrid::declined: break;
    }
    return 0U;
}

}  // namespace strix::ops::recur::gdn_core

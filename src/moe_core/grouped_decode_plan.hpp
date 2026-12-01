#pragma once

#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/compact_route_plan.hpp"

namespace strix::moe_core::grouped_decode {

// A long run of one expert is split to keep enough independent work on the grid.
// Each projection can consume the shorter tail with a smaller register tile.
inline constexpr unsigned kTileAssignments = 16U;
inline constexpr unsigned kMinRows = 8U;

constexpr unsigned tile_capacity(unsigned rows, unsigned top_k, unsigned experts) {
    return device_grouped::tile_bound(rows, top_k, experts, kTileAssignments);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
struct Routes {
    const unsigned* ids;
    const unsigned* status;
    device_grouped::CsrTables csr;
    unsigned* tile_count;
};

template<unsigned Experts, unsigned TopK>
struct CsrPolicy : device_grouped::CsrPolicy<Experts, TopK> {
    using View = Routes;

    __device__ static const auto& tables(const View& v) { return v.csr; }
    __device__ static const unsigned* routes(const View& v, unsigned row) {
        return v.ids + std::size_t{row} * TopK;
    }
    __device__ static unsigned expert(const View& v, unsigned row, unsigned slot) {
        return routes(v, row)[slot];
    }
    // A failed row must not suppress the rest of the batch. Keep valid slots
    // of other rows, including replayed duplicates. The epilogue owns row validity.
    __device__ static bool kept(const View& v, unsigned row, unsigned slot) {
        return (!v.status || v.status[row] == 0U) && expert(v, row, slot) < Experts;
    }
    __device__ static unsigned status(const View&, unsigned) { return 0U; }
    template<bool>
    __device__ static bool invalid(const View&, unsigned, unsigned, unsigned, unsigned, bool&) { return false; }
    __device__ static void certificate(const View&) {}
    __device__ static void failure(const View& v, unsigned tid, unsigned, unsigned, unsigned) {
        if (tid == 0U) *v.tile_count = 0U;
    }
    __device__ static void summary(const View& v, unsigned tid, unsigned, unsigned, unsigned tiles,
                                   unsigned, unsigned, unsigned, unsigned, const unsigned*) {
        if (tid == 0U) *v.tile_count = tiles;
    }
};

template<unsigned Experts, unsigned TopK>
using Planner = device_plan::PackedPlan<CsrPolicy<Experts, TopK>>;

template<unsigned Experts, unsigned TopK>
inline auto enqueue_plan(const Routes& routes, unsigned rows, std::span<unsigned> scratch,
                         device_plan::detail::Stream stream) {
    const unsigned assignments = rows * TopK;
    if (assignments <= 128U) {
        const auto& c = routes.csr;
        return enqueue_compact<Experts>(
            {routes.ids, routes.status, assignments, TopK, 0U, Experts},
            {routes.tile_count, c.experts, c.begins, c.rows, c.slots, nullptr, c.offsets, nullptr,
             0U, kTileAssignments, true}, stream);
    }
    return Planner<Experts, TopK>::enqueue(routes, rows, Experts, TopK, kTileAssignments,
                                          scratch.data(), stream, false, true);
}

struct Tile {
    const unsigned* rows;
    const unsigned* slots;
    unsigned expert;
    unsigned count;
};

__device__ inline Tile tile(const Routes& routes, unsigned index) {
    const auto& csr = routes.csr;
    const unsigned expert = csr.experts[index];
    const unsigned first = csr.begins[index];
    const unsigned remaining = csr.offsets[expert + 1U] - first;
    return {csr.rows + first, csr.slots + first, expert, min(remaining, kTileAssignments)};
}

#endif

}  // namespace strix::moe_core::grouped_decode

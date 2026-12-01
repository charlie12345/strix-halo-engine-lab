#pragma once

#include "moe_core/device_grouped_plan.hpp"
#include "strix/moe/expert_union.hpp"
#include "moe_core/compact_route_plan.hpp"

namespace strix::moe_core::grouped_decode {

// A long run of one expert is split to keep enough independent work on the grid.
// Each projection can consume the shorter tail with a smaller register tile.
inline constexpr unsigned kTileAssignments = 16U;
inline constexpr unsigned kMinRows = 8U;

constexpr unsigned tile_capacity(unsigned rows, unsigned top_k, unsigned experts) {
    return device_grouped::tile_bound(rows, top_k, experts, kTileAssignments);
}

// The small decode tables have the same expert/row order in both arms.
inline bool admit(unsigned rows, unsigned min_rows) {
    return rows >= min_rows && selected();
}

// Count, tile experts, tile starts plus sentinel, rows, slots.
constexpr std::uint64_t compact_tile_bytes(unsigned rows, unsigned top_k, unsigned experts) {
    return (2U + 2U * std::uint64_t{tile_capacity(rows, top_k, experts)} +
            2U * std::uint64_t{rows} * top_k) * sizeof(unsigned);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GROUPED_DECODE_HD __host__ __device__
#else
#define STRIX_GROUPED_DECODE_HD
#endif

STRIX_GROUPED_DECODE_HD inline bool valid_route_assignment(const unsigned* ids, unsigned assignment,
                                                          unsigned top_k, unsigned first, unsigned end) {
    const unsigned expert = ids[assignment];
    if (expert < first || expert >= end) return false;
    for (unsigned prior = assignment - assignment % top_k; prior < assignment; ++prior)
        if (ids[prior] == expert) return false;
    return true;
}

#undef STRIX_GROUPED_DECODE_HD

#if defined(__HIPCC__) || defined(__CUDACC__)
inline CompactOutput compact_tile_output(unsigned* count, unsigned rows, unsigned top_k, unsigned experts) {
    const unsigned capacity = tile_capacity(rows, top_k, experts);
    auto* tile_experts = count + 1U;
    auto* begins = tile_experts + capacity;
    auto* token_rows = begins + capacity + 1U;
    return {count, tile_experts, begins, token_rows, token_rows + rows * top_k,
            nullptr, nullptr, nullptr, 0U, kTileAssignments, true};
}

template<unsigned Experts, unsigned Threads, unsigned InvalidRoute>
__global__ __launch_bounds__(Threads) void checked_compact_tiles(CompactRoutes routes, CompactOutput out,
                                                               unsigned* status) {
    __shared__ unsigned invalid;
    if (threadIdx.x == 0U) invalid = 0U;
    __syncthreads();
    for (unsigned a = threadIdx.x; a < routes.assignments; a += Threads)
        if (!valid_route_assignment(routes.ids, a, routes.top_k, routes.first, routes.end))
            atomicOr(&invalid, InvalidRoute);
    __syncthreads();
    if (invalid != 0U) {
        if (threadIdx.x == 0U) {
            *out.count = 0U;
            out.begins[0] = 0U;
            atomicOr(status, invalid);
        }
        return;
    }
    build_compact<Experts, Threads>(routes, out);
}

namespace row_mask = ::strix::moe::expert_union;

// Fixed row-mask layout for callers with a small verify window. The tile
// sequence follows the first occurrence of each expert in the route image.
template<unsigned InvalidRoute>
__global__ __launch_bounds__(row_mask::max_assignments)
void row_mask_tiles(const unsigned* ids, unsigned rows, unsigned top_k, unsigned experts,
                    row_mask::Plan* plan, unsigned* status) {
    __shared__ unsigned firsts[row_mask::max_assignments], offsets[row_mask::max_assignments], invalid;
    __shared__ row_mask::Entry entries[row_mask::max_assignments];
    const unsigned tid = threadIdx.x, assignments = rows * top_k;
    if (tid == 0U) invalid = 0U;
    __syncthreads();
    if (tid < assignments && !valid_route_assignment(ids, tid, top_k, 0U, experts))
        atomicOr(&invalid, InvalidRoute);
    __syncthreads();
    if (invalid != 0U) {
        if (tid == 0U) {
            plan->header = {0U, rows, top_k, 0U};
            atomicOr(status, invalid);
        }
        return;
    }

    entries[tid].expert = 0U;
    for (unsigned r = 0; r < row_mask::max_rows; ++r) entries[tid].slot[r] = row_mask::no_slot;
    unsigned first = tid;
    if (tid < assignments) {
        for (unsigned a = 0; a < tid; ++a) {
            if (ids[a] != ids[tid]) continue;
            first = a;
            break;
        }
        firsts[tid] = first == tid;
    }
    __syncthreads();
    unsigned prefix = 0U;
    if (tid < assignments) {
        for (unsigned a = 0; a < tid; ++a) prefix += firsts[a];
        offsets[tid] = prefix;
    }
    __syncthreads();
    if (tid < assignments) {
        auto& entry = entries[offsets[first]];
        if (first == tid) entry.expert = ids[tid];
        entry.slot[tid / top_k] = static_cast<std::uint8_t>(tid % top_k);
        if (tid == assignments - 1U) plan->header = {prefix + firsts[tid], rows, top_k, 0U};
    }
    __syncthreads();
    plan->entries[tid] = entries[tid];
}

// Reference producer for a whole-expert decode table. The output follows
// the same layout and ordering as build_compact, including the inverse.
template<unsigned Experts, unsigned Threads>
__device__ void build_decode_table(const unsigned* ids, unsigned rows, unsigned top_k,
                                   CompactOutput out, bool compact) {
    static_assert(Experts <= Threads);
    const unsigned assignments = rows * top_k;
    if (compact) {
        build_compact<Experts, Threads>({ids, nullptr, assignments, top_k, 0U, Experts}, out);
        return;
    }

    __shared__ unsigned counts[Experts];
    const unsigned tid = threadIdx.x;
    if (tid < Experts) {
        unsigned count = 0;
        for (unsigned a = 0; a < assignments; ++a) count += ids[a] == tid;
        counts[tid] = count;
    }
    __syncthreads();
    if (tid == 0U) {
        unsigned tiles = 0U, pairs = 0U;
        for (unsigned expert = 0U; expert < Experts; ++expert) {
            if (counts[expert] == 0U) continue;
            out.experts[tiles] = expert;
            out.begins[tiles++] = pairs;
            pairs += counts[expert];
        }
        out.begins[tiles] = pairs;
        *out.count = tiles;
    }
    __syncthreads();
    if (tid < *out.count) {
        const unsigned expert = out.experts[tid];
        unsigned pair = out.begins[tid];
        for (unsigned a = 0; a < assignments; ++a) {
            if (ids[a] != expert) continue;
            out.rows[pair] = a / top_k;
            out.inverse[a] = pair++;
        }
    }
    __syncthreads();
}

// Both arms use the router's original combine order. The router guarantees
// the ids within a row are distinct.
__device__ inline unsigned ascending_slot(const unsigned* ids, unsigned top_k, unsigned slot) {
    unsigned rank = 0U;
    for (unsigned k = 0; k < top_k; ++k) rank += ids[k] < ids[slot];
    return rank;
}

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
inline auto enqueue_plan(const Routes& routes, unsigned rows, unsigned* scratch,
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
                                          scratch, stream, false, true);
}

struct Tile {
    const unsigned* rows;
    const unsigned* slots;
    unsigned expert;
    unsigned count;

    __device__ bool assignment(unsigned job, unsigned& row, unsigned& slot) const {
        row = rows[job];
        slot = slots[job];
        return true;
    }
};

__device__ inline Tile tile(const CompactOutput& plan, unsigned index) {
    if (index >= *plan.count) return {};
    const unsigned first = plan.begins[index];
    return {plan.rows + first, plan.slots + first, plan.experts[index], plan.begins[index + 1U] - first};
}

struct MaskTile {
    const row_mask::Entry* entry;
    unsigned expert;
    unsigned count;

    __device__ bool assignment(unsigned job, unsigned& row, unsigned& slot) const {
        row = job;
        slot = entry->slot[job];
        return slot != row_mask::no_slot;
    }
};

__device__ inline MaskTile tile(const row_mask::Plan* plan, unsigned index) {
    if (index >= plan->header.count) return {};
    return {plan->entries + index, plan->entries[index].expert, plan->header.rows};
}

__device__ inline Tile tile(const Routes& routes, unsigned index) {
    const auto& csr = routes.csr;
    const unsigned expert = csr.experts[index];
    const unsigned first = csr.begins[index];
    const unsigned remaining = csr.offsets[expert + 1U] - first;
    return {csr.rows + first, csr.slots + first, expert, min(remaining, kTileAssignments)};
}

#endif

}  // namespace strix::moe_core::grouped_decode

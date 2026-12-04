#pragma once

// Device build of the expert tile plan; bytes identical to
// strix::moe_core::expert_tile_plan::build_host. One CTA, dynamic shared memory
// 2 * experts * sizeof(unsigned). Docs: wave4/merge/moeport-SPEC.md

#include <cuda_runtime.h>

#include "moe_core/expert_tile_plan.hpp"

namespace strix::cuda::core::expert_tile_plan {

namespace etp = strix::moe_core::expert_tile_plan;

__global__ void build_kernel(const int* __restrict__ ids, unsigned rows, unsigned top_k, unsigned experts,
                             etp::Plan p, unsigned* __restrict__ tiles,
                             unsigned* __restrict__ sorted_assignment) {
    extern __shared__ unsigned smem[];
    unsigned* count = smem;            // per expert: assignments, then row base
    unsigned* tile0 = smem + experts;  // per expert: first tile index
    const unsigned assignments = rows * top_k;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    for (unsigned i = threadIdx.x; i < p.rows; i += blockDim.x) sorted_assignment[i] = etp::kEmpty;
    for (unsigned t = threadIdx.x; t < p.max_ctas; t += blockDim.x) {
        tiles[t] = etp::kEmpty;
        tiles[p.max_ctas + t] = 0u;
    }
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) {
        unsigned n = 0u;
        for (unsigned a = 0; a < assignments; ++a) {
            const int id = ids[a];
            n += (id >= 0 && static_cast<unsigned>(id) == e) ? 1u : 0u;
        }
        count[e] = n;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned base = 0u;
        unsigned live = 0u;
        for (unsigned e = 0; e < experts; ++e) {
            const unsigned n_tiles = (count[e] + p.tile - 1u) / p.tile;
            tile0[e] = live;
            live += n_tiles;
            const unsigned b = base;
            base += n_tiles * p.tile;
            count[e] = b;
        }
        tiles[2u * p.max_ctas] = live;
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) {
        const unsigned base = count[e];
        unsigned n = 0u;
        for (unsigned a = 0; a < assignments; ++a) {
            const int id = ids[a];
            if (id >= 0 && static_cast<unsigned>(id) == e) sorted_assignment[base + n++] = a;
        }
        const unsigned n_tiles = (n + p.tile - 1u) / p.tile;
        for (unsigned t = 0; t < n_tiles; ++t) {
            tiles[tile0[e] + t] = e;
            const unsigned end = base + (t + 1u) * p.tile;
            tiles[p.max_ctas + tile0[e] + t] = end < base + n ? end : base + n;
        }
    }
}

inline cudaError_t build(const int* ids, unsigned rows, unsigned top_k, unsigned experts, etp::Plan p,
                         unsigned* tiles, unsigned* sorted_assignment, cudaStream_t stream) {
    const size_t smem = 2u * static_cast<size_t>(experts) * sizeof(unsigned);
    build_kernel<<<1, 256, smem, stream>>>(ids, rows, top_k, experts, p, tiles, sorted_assignment);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::expert_tile_plan

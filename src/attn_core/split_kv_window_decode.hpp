#pragma once
// Home: shared (strix::attn_core::split_kv_window). Split-KV ("3D") sliding-window block attention for the DFlash
// drafter's bidirectional block: the TURBO lever STRIX_DRAFT_SPLITKV_WINDOW (default off).
//
// Attribution: the segment layout and segment reduce follow an Apache-2.0 split-KV attention kernel
// (http://www.apache.org/licenses/LICENSE-2.0); provenance kept in the package TICKET.
//
// Algorithm:
//   - Launch: 16-key tiles, 16 packed (query row, head in group) rows per program (16 / group query rows),
//     16 key segments, grid (query blocks, KV heads, 16), 128 threads. Admitted for <= 8 block rows and a nonzero
//     window; otherwise the caller keeps the incumbent path.
//   - Segment layout: the tiles from the window's left edge to anchor + rows split into 16 equal runs; each program
//     walks its run intersected with its query block's key union.
//   - Per tile: S = dot(bf16 Q, bf16 K) with fp32 accumulation, an online softmax step with an unrounded row sum and
//     bf16 P in P @ V, initial state M = -inf, L = 1.
//   - Reduce: per (query row, head) over the active segments: max of non-empty segments, scaled sums and outputs,
//     through the shared dense::merge_block_split_component.
//   - Mask: the drafter's (mask::block_range / block_row_range); scores in log2 units (Policy::kScaleLog2, exp2);
//     KV is the wrapped BF16 ring (slot = position % slots); Q is FP32 rounded to BF16 at load. Records are
//     [M, L, acc[dim]] per (query row, head, segment), the dense key-split record form.
#include "attn_core/dense_flash_keysplit.hpp"
#include "attn_core/masks.hpp"
#include "strix/attn/cache_rows.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <math.h>
#include <span>
#include <vector>

#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "attn_core/prepared_gqa_attention.hpp"
#include <hip/hip_runtime.h>
#define STRIX_SKW_HD __host__ __device__
#else
#define STRIX_SKW_HD
#endif

namespace strix::attn_core::split_kv_window {

inline constexpr unsigned kTile = 16U;          // keys per tile
inline constexpr unsigned kBlockM = 16U;        // packed rows per program
inline constexpr unsigned kSegments = 16U;      // key segments per block
inline constexpr unsigned kMax3dQueryLen = 8U;  // admitted block rows
inline constexpr unsigned kThreads = 128U;      // 4 x wave32

STRIX_SKW_HD constexpr unsigned cdiv(unsigned a, unsigned b) { return (a + b - 1U) / b; }

struct Layout {
    unsigned base_tile, tiles_per_segment, active;
};

// The window's tiles of a query block ending at seq_len - 1, in 16 equal runs.
STRIX_SKW_HD constexpr Layout segment_layout(unsigned seq_len, unsigned window) {
    const unsigned reach = window + kTile;
    const unsigned base_tile = (seq_len > reach ? seq_len - reach : 0U) / kTile;
    const unsigned tiles = cdiv(seq_len, kTile) - base_tile;
    const unsigned per = cdiv(tiles, kSegments);
    return {base_tile, per, cdiv(tiles, per)};
}

// Admission for one non-causal block (the group must pack into the 16 rows).
STRIX_SKW_HD constexpr bool admits(unsigned rows, unsigned window, unsigned group) {
    return rows != 0U && rows <= kMax3dQueryLen && window != 0U && group != 0U && group <= kBlockM &&
        kBlockM % group == 0U;
}

STRIX_SKW_HD constexpr unsigned query_blocks(unsigned rows, unsigned group) { return cdiv(rows, kBlockM / group); }

constexpr std::size_t workspace_floats(unsigned rows, unsigned heads, unsigned dim) {
    return std::size_t{kSegments} * rows * heads * (dim + 2U);
}

// Keys visible to a query row (the drafter's mask) and their union over a q-block's rows.
STRIX_SKW_HD constexpr mask::Range row_keys(unsigned anchor, unsigned rows, unsigned row, unsigned window,
                                            bool row_window) {
    return row_window ? mask::block_row_range(anchor, rows, row, window) : mask::block_range(anchor, rows, window);
}

// The segment's tiles intersected with the q-block's key tiles.
struct TileLoop {
    unsigned lo, hi;
};
STRIX_SKW_HD constexpr TileLoop tile_loop(unsigned anchor, unsigned rows, unsigned window, bool row_window,
                                          unsigned first_row, unsigned segment) {
    const unsigned seq_len = anchor + rows;
    const Layout layout = segment_layout(seq_len, window);
    const unsigned tile_start = row_keys(anchor, rows, first_row, window, row_window).begin / kTile;
    const unsigned tile_end = cdiv(seq_len, kTile);
    const unsigned seg_lo = layout.base_tile + segment * layout.tiles_per_segment;
    const unsigned seg_hi = seg_lo + layout.tiles_per_segment;
    const unsigned lo = seg_lo > tile_start ? seg_lo : tile_start;
    const unsigned hi = seg_hi < tile_end ? seg_hi : tile_end;
    return {lo, hi > lo ? hi : lo};
}

// Record of (query row, head, segment): [M, L, acc[dim]] in log2 score units; records of one (row, head) are
// contiguous in segment order so dense::BlockSplitRecords reads them with pitch dim + 2.
STRIX_SKW_HD constexpr std::size_t record_offset(unsigned row, unsigned head, unsigned segment, unsigned heads,
                                                 unsigned dim) {
    return ((std::size_t{row} * heads + head) * kSegments + segment) * (dim + 2U);
}

struct Exp2Math {
    STRIX_SKW_HD static float exp2(float x) { return exp2f(x); }
    STRIX_SKW_HD static float fma(float a, float b, float c) { return fmaf(a, b, c); }
};

STRIX_SKW_HD inline float bf16_round(float x) { return attn::cache_rows::decode(attn::cache_rows::encode(x)); }

// Host statement of the same partition (segments, tiles, step order, bf16 operand rounding, merge). The device
// kernel's sums run in a different association order; the fixture compares the two with a tolerance.
struct HostProblem {
    const float* queries;        // [row][head][dim]
    const std::uint16_t* keys;   // [slot][kv head][dim]
    const std::uint16_t* values;
    float* output;               // [row][head][dim]
    unsigned rows, kv_heads, group, dim, anchor, window, slots;
    bool row_window;
    float scale_log2;
};

inline void host_reference(const HostProblem& p) {
    const unsigned heads = p.kv_heads * p.group, block_q = kBlockM / p.group, width = p.kv_heads * p.dim;
    std::vector<float> records(workspace_floats(p.rows, heads, p.dim), 0.0F);
    const Layout layout = segment_layout(p.anchor + p.rows, p.window);
    for (unsigned qb = 0; qb < query_blocks(p.rows, p.group); ++qb)
        for (unsigned kvh = 0; kvh < p.kv_heads; ++kvh)
            for (unsigned seg = 0; seg < layout.active; ++seg) {
                const TileLoop loop = tile_loop(p.anchor, p.rows, p.window, p.row_window, qb * block_q, seg);
                for (unsigned m = 0; m < kBlockM; ++m) {
                    const unsigned row = qb * block_q + m / p.group, head = kvh * p.group + m % p.group;
                    if (row >= p.rows) continue;
                    const mask::Range keys = row_keys(p.anchor, p.rows, row, p.window, p.row_window);
                    const float* q = p.queries + (std::size_t{row} * heads + head) * p.dim;
                    float M = mask::excluded_score, L = 1.0F;
                    std::vector<float> acc(p.dim, 0.0F);
                    for (unsigned t = loop.lo; t < loop.hi; ++t) {
                        float s[kTile];
                        float tile_max = mask::excluded_score;
                        for (unsigned j = 0; j < kTile; ++j) {
                            const unsigned key = t * kTile + j;
                            s[j] = mask::excluded_score;
                            if (key < keys.begin || key >= keys.end) continue;
                            const std::size_t k0 = std::size_t{key % p.slots} * width + kvh * p.dim;
                            float dot = 0.0F;
                            for (unsigned d = 0; d < p.dim; ++d)
                                dot = std::fma(bf16_round(q[d]), attn::cache_rows::decode(p.keys[k0 + d]), dot);
                            s[j] = dot * p.scale_log2;
                            tile_max = std::fmax(tile_max, s[j]);
                        }
                        const float mj = std::fmax(M, tile_max);
                        const float safe = mj > mask::excluded_score ? mj : 0.0F;
                        float l = 0.0F, pb[kTile];
                        for (unsigned j = 0; j < kTile; ++j) {
                            const float w = std::exp2(s[j] - safe);
                            l += w;
                            pb[j] = bf16_round(w);
                        }
                        const float alpha = std::exp2(M - safe);
                        L = L * alpha + l;
                        M = mj;
                        for (unsigned d = 0; d < p.dim; ++d) {
                            float pv = 0.0F;
                            for (unsigned j = 0; j < kTile; ++j) {
                                const unsigned key = t * kTile + j;
                                if (key < keys.begin || key >= keys.end) continue;
                                const std::size_t v0 = std::size_t{key % p.slots} * width + kvh * p.dim;
                                pv = std::fma(pb[j], attn::cache_rows::decode(p.values[v0 + d]), pv);
                            }
                            acc[d] = acc[d] * alpha + pv;
                        }
                    }
                    float* r = records.data() + record_offset(row, head, seg, heads, p.dim);
                    r[0] = M;
                    r[1] = M > mask::excluded_score ? L : 0.0F;
                    for (unsigned d = 0; d < p.dim; ++d) r[2U + d] = acc[d];
                }
            }
    for (unsigned row = 0; row < p.rows; ++row)
        for (unsigned head = 0; head < heads; ++head) {
            const dense::BlockSplitRecords rec{records.data() + record_offset(row, head, 0U, heads, p.dim),
                                               p.dim + 2U, layout.active};
            for (unsigned d = 0; d < p.dim; ++d)
                p.output[(std::size_t{row} * heads + head) * p.dim + d] =
                    dense::merge_block_split_component<Exp2Math>(rec, d);
        }
}

#if defined(__HIPCC__)
// One program = (q-block, KV head, segment): 16 x 16 tiles of the segment, online softmax, one record.
template <class Policy, bool RowWindow>
__global__ __launch_bounds__(kThreads) void segment_kernel(dense::PreparedBf16Args a, const std::uint32_t* device_anchor,
                                                          float* records) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group, BQ = kBlockM / G;
    static_assert(D == kThreads, "one value column per thread");
    static_assert(kBlockM % G == 0U);
    __shared__ float q_s[kBlockM][D + 1U];
    __shared__ float k_s[kTile][D + 1U];
    __shared__ float v_s[kTile][D];
    __shared__ float s_s[kBlockM][kTile + 1U];
    __shared__ float p_s[kBlockM][kTile];
    __shared__ float alpha_s[kBlockM];
    __shared__ unsigned lo_s[kBlockM];

    const unsigned anchor = device_anchor ? *device_anchor : a.first_position;
    const unsigned qb = blockIdx.x, kvh = blockIdx.y, seg = blockIdx.z, tid = threadIdx.x;
    const unsigned heads = a.kv_heads * G, width = a.kv_heads * D, seq_len = anchor + a.rows;
    const Layout layout = segment_layout(seq_len, a.window);
    if (qb * BQ >= a.rows || seg >= layout.active) return;
    const TileLoop loop = tile_loop(anchor, a.rows, a.window, RowWindow, qb * BQ, seg);

    for (unsigned i = tid; i < kBlockM * D; i += kThreads) {
        const unsigned m = i / D, d = i % D, row = qb * BQ + m / G, head = kvh * G + m % G;
        q_s[m][d] = row < a.rows ? bf16_round(a.queries[(std::size_t{row} * heads + head) * D + d]) : 0.0F;
    }
    if (tid < kBlockM) {
        const unsigned row = qb * BQ + tid / G;
        lo_s[tid] = row < a.rows ? row_keys(anchor, a.rows, row, a.window, RowWindow).begin : seq_len;
    }
    __syncthreads();
    float acc[kBlockM];
    for (unsigned m = 0; m < kBlockM; ++m) acc[m] = 0.0F;
    float M = mask::excluded_score, L = 1.0F;  // owned by threads tid < kBlockM (row tid)

    for (unsigned t = loop.lo; t < loop.hi; ++t) {
        __syncthreads();
        for (unsigned i = tid; i < kTile * D; i += kThreads) {
            const unsigned j = i / D, d = i % D, key = t * kTile + j;
            const bool live = key >= lo_s[0] && key < seq_len;  // rows' lower bounds rise with the row
            const std::size_t at = std::size_t{a.wrapped ? key % a.cache_slots : key} * width + kvh * D + d;
            k_s[j][d] = live ? attn::cache_rows::decode(a.keys[at]) : 0.0F;
            v_s[j][d] = live ? attn::cache_rows::decode(a.values[at]) : 0.0F;
        }
        __syncthreads();
        // S: two scores per thread (16 x 16 = 256).
        for (unsigned e = tid; e < kBlockM * kTile; e += kThreads) {
            const unsigned m = e / kTile, j = e % kTile, key = t * kTile + j;
            float dot = 0.0F;
#pragma unroll 8
            for (unsigned d = 0; d < D; ++d) dot = fmaf(q_s[m][d], k_s[j][d], dot);
            const bool live = qb * BQ + m / G < a.rows && key >= lo_s[m] && key < seq_len;
            s_s[m][j] = live ? dot * Policy::kScaleLog2 : mask::excluded_score;
        }
        __syncthreads();
        if (tid < kBlockM) {  // softmax_step for row tid
            float tile_max = mask::excluded_score;
            for (unsigned j = 0; j < kTile; ++j) tile_max = fmaxf(tile_max, s_s[tid][j]);
            const float mj = fmaxf(M, tile_max), safe = mj > mask::excluded_score ? mj : 0.0F;
            float l = 0.0F;
            for (unsigned j = 0; j < kTile; ++j) {
                const float w = exp2f(s_s[tid][j] - safe);
                l += w;
                p_s[tid][j] = bf16_round(w);
            }
            const float alpha = exp2f(M - safe);
            L = L * alpha + l;
            M = mj;
            alpha_s[tid] = alpha;
        }
        __syncthreads();
        // acc[m][d = tid] = acc * alpha + P @ V (masked keys hold P = 0 and V = 0).
        for (unsigned m = 0; m < kBlockM; ++m) {
            float pv = 0.0F;
#pragma unroll
            for (unsigned j = 0; j < kTile; ++j) pv = fmaf(p_s[m][j], v_s[j][tid], pv);
            acc[m] = acc[m] * alpha_s[m] + pv;
        }
    }
    for (unsigned m = 0; m < kBlockM; ++m) {
        const unsigned row = qb * BQ + m / G, head = kvh * G + m % G;
        if (row < a.rows) records[record_offset(row, head, seg, heads, D) + 2U + tid] = acc[m];
    }
    if (tid < kBlockM) {
        const unsigned row = qb * BQ + tid / G, head = kvh * G + tid % G;
        if (row < a.rows) {
            float* r = records + record_offset(row, head, seg, heads, D);
            r[0] = M;
            r[1] = M > mask::excluded_score ? L : 0.0F;
        }
    }
}

// Segment reduce: one program per (query row, head), one thread per value column.
template <class Policy>
__global__ __launch_bounds__(Policy::Shape::dim) void reduce_kernel(dense::PreparedBf16Args a,
                                                                   const std::uint32_t* device_anchor,
                                                                   const float* records) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned anchor = device_anchor ? *device_anchor : a.first_position;
    const unsigned row = blockIdx.x, head = blockIdx.y, heads = a.kv_heads * G;
    const Layout layout = segment_layout(anchor + a.rows, a.window);
    const dense::BlockSplitRecords rec{records + record_offset(row, head, 0U, heads, D), D + 2U, layout.active};
    a.output[(std::size_t{row} * heads + head) * D + threadIdx.x] =
        dense::merge_block_split_component<Exp2Math>(rec, threadIdx.x);
}

// The caller enqueues the ring stores for anchor .. anchor + rows first. device_anchor (graph replay) supplies the
// anchor at run time; the grid depends only on rows and the KV heads (fixed per captured graph).
template <class Policy, bool RowWindow>
hipError_t launch(const dense::PreparedBf16Args& args, const std::uint32_t* device_anchor, std::span<float> workspace,
                  hipStream_t stream) {
    constexpr unsigned D = Policy::Shape::dim, G = Policy::Shape::group;
    const unsigned heads = args.kv_heads * G;
    if (!Policy::valid(args) || !admits(args.rows, args.window, G) ||
        workspace.size() < workspace_floats(args.rows, heads, D))
        return hipErrorInvalidValue;
    const dim3 grid(query_blocks(args.rows, G), args.kv_heads, kSegments);
    hipLaunchKernelGGL((segment_kernel<Policy, RowWindow>), grid, dim3(kThreads), 0, stream, args, device_anchor,
                       workspace.data());
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    hipLaunchKernelGGL((reduce_kernel<Policy>), dim3(args.rows, heads), dim3(D), 0, stream, args, device_anchor,
                       static_cast<const float*>(workspace.data()));
    return hipGetLastError();
}
#endif

}  // namespace strix::attn_core::split_kv_window

#undef STRIX_SKW_HD

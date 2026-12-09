#pragma once

// Shortlist LM head of the block drafter: device bodies (HIP kernels below; the same bodies run on the host in
// tests/dflash_shortlist_head_tests.cpp). Home: shared (strix::spec::dflash::shortlist). Policy and the hot-rare table:
// include/strix/spec/dflash/shortlist_head.hpp.
//
// One launch scores a proposal row against the candidates [static | control | dynamic slots] and keeps the top-k
// without a logit plane: each thread holds a canonical top-k list in registers (row_ops::RegTopList) while it scans
// its candidates, then the workgroup plays the lists off pairwise through LDS (the tournament of the one-pass top-k,
// row_ops::TopOnePass) until thread 0 holds the row's list. The only device memory written is the k (value, id)
// pairs per (row, segment).
//
// Statement (the bits): logit(row, id) = fma_dot(hidden[row], W[id]) with W the BF16 head rows and a fixed FP32
// reduction (eight fma lanes, tail into lane zero, a fixed tree), identical on the host and the device. The order of
// the list is row_ops::better (value descending, then the lower id), a strict total order over distinct ids, so every
// segmentation and merge tree yields the same k pairs: the fused result equals the canonical top-k of the candidates'
// logits bit for bit, and equals the full-vocabulary top-k of the same statement whenever that top-k is covered.
// A non-finite logit raises the failure word and never enters.
//
// This body is the scalar reference form of the epilogue. Binding the tournament to the shared LM-head GEMM family
// (and to a packed shortlist image) is that family's trait, outside this file.

#include "dflash_rows.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <math.h>
#include <utility>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SHORTLIST_KERNEL_HD __host__ __device__
#else
#define STRIX_SHORTLIST_KERNEL_HD
#endif

namespace strix::spec::dflash::shortlist {

// The head rows a pass reads. Static and control ids read the target's BF16 head table in place; a dynamic slot reads
// its gathered row.
struct Image {
    Geometry geometry;
    const std::uint16_t* table;     // BF16 [vocab][hidden], the target's head rows
    const std::uint16_t* hot_rows;  // BF16 [dynamic_rows][hidden], gathered
    const std::uint32_t* hot_ids;   // [dynamic_rows], kNoToken = empty slot
    unsigned hidden;

    struct Candidate {
        std::uint32_t id;
        const std::uint16_t* row;  // null: an empty dynamic slot
    };
    [[nodiscard]] STRIX_SHORTLIST_KERNEL_HD Candidate candidate(std::uint32_t index) const {
        if (index < geometry.static_rows) return {index, table + std::size_t{index} * hidden};
        index -= geometry.static_rows;
        const std::uint32_t control = geometry.control_rows();
        if (index < control) {
            const std::uint32_t id = geometry.control_id(index);
            return {id, table + std::size_t{id} * hidden};
        }
        index -= control;
        const std::uint32_t id = hot_ids[index];
        return {id, id == kNoToken ? nullptr : hot_rows + std::size_t{index} * hidden};
    }
};

// One correctly rounded fused multiply-add on the host and on either device.
[[nodiscard]] STRIX_SHORTLIST_KERNEL_HD inline float fused_madd(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return __builtin_fmaf(a, b, c);
#endif
}

// Fixed FP32 reduction with fused multiply-adds: host and device produce the same bits.
[[nodiscard]] STRIX_SHORTLIST_KERNEL_HD inline float fma_dot(const float* hidden_row, const std::uint16_t* weights,
                                                             unsigned width) {
    float partials[8]{};
    unsigned i = 0U;
    const unsigned full = width - width % 8U;
    for (; i < full; i += 8U)
        for (unsigned lane = 0U; lane < 8U; ++lane)
            partials[lane] = fused_madd(row_ops::decode_bf16(weights[i + lane]), hidden_row[i + lane], partials[lane]);
    for (; i < width; ++i) partials[0] = fused_madd(row_ops::decode_bf16(weights[i]), hidden_row[i], partials[0]);
    return ((partials[0] + partials[1]) + (partials[2] + partials[3])) +
           ((partials[4] + partials[5]) + (partials[6] + partials[7]));
}

// Bring the device image up to the table: element i copies one BF16 of one updated slot's head row.
struct GatherHotRows {
    const SlotUpdate* updates;  // [count], distinct slots (HotRareTable::drain_updates)
    const std::uint16_t* table;
    std::uint16_t* hot_rows;
    std::uint32_t* hot_ids;
    unsigned hidden;
    STRIX_SHORTLIST_KERNEL_HD void operator()(std::size_t i) const {
        const SlotUpdate update = updates[i / hidden];
        const auto column = i % hidden;
        if (column == 0U) hot_ids[update.slot] = update.token;
        if (update.token != kNoToken)
            hot_rows[std::size_t{update.slot} * hidden + column] = table[std::size_t{update.token} * hidden + column];
    }
};

// Fused score + top-k of the shortlist candidates. One workgroup of `threads` per (proposal row, segment).
struct FusedTop {
    static constexpr unsigned threads = 256U;
    Image image;
    const float* hidden;     // [rows][image.hidden] proposal rows
    unsigned segments;       // candidate segments per row (>= 1)
    float* out_values;       // [rows][segments][K]
    std::uint32_t* out_ids;
    unsigned* failure;

    struct Span {
        std::uint32_t begin, end;
    };
    [[nodiscard]] STRIX_SHORTLIST_KERNEL_HD Span segment(unsigned index) const {
        const std::uint32_t total = image.geometry.candidates();
        const std::uint32_t per = (total + segments - 1U) / segments;
        const std::uint32_t begin = index * per < total ? index * per : total;
        return {begin, total - begin < per ? total : begin + per};
    }

    // Thread t of (row, segment): candidates begin + t, begin + t + threads, ... into its register list.
    template <unsigned K>
    STRIX_SHORTLIST_KERNEL_HD void scan(unsigned row, unsigned segment_index, unsigned t,
                                         row_ops::RegTopList<K>& list) const {
        list.clear();
        const Span span = segment(segment_index);
        const float* h = hidden + std::size_t{row} * image.hidden;
        bool bad = false;
        for (std::uint32_t at = span.begin + t; at < span.end; at += threads) {
            const Image::Candidate candidate = image.candidate(at);
            if (candidate.row == nullptr) continue;
            const float value = fma_dot(h, candidate.row, image.hidden);
            if (!row_ops::finite(value)) {
                bad = true;
                continue;
            }
            list.offer(value, candidate.id);
        }
        if (bad) row_ops::reject(failure);
    }

    [[nodiscard]] STRIX_SHORTLIST_KERNEL_HD std::size_t out_offset(unsigned row, unsigned segment_index,
                                                                    unsigned k) const {
        return (std::size_t{row} * segments + segment_index) * k;
    }

    // The segments' lists of a row into the row's list (one element per row; identity when segments == 1).
    [[nodiscard]] row_ops::MergeTop merge(unsigned k, float* values, std::uint32_t* ids) const {
        return {out_values, out_ids, segments, segments, k, values, ids};
    }
};

// The workgroup tournament on the host: the lists of threads [s, 2 s) are absorbed by threads [0, s), s halving, as
// the kernel does across its barriers. lists holds FusedTop::threads entries; entry 0 is the result.
template <unsigned K>
inline void host_tournament(row_ops::RegTopList<K>* lists) {
    for (unsigned s = FusedTop::threads / 2U; s > 0U; s >>= 1U)
        for (unsigned t = 0U; t < s; ++t)
            row_ops::TopOnePass::absorb(lists[t], lists[t + s].value, lists[t + s].id);
}

#if defined(__HIPCC__)
template <unsigned K>
__global__ __launch_bounds__(FusedTop::threads) void fused_top_kernel(FusedTop top) {
    constexpr unsigned T = FusedTop::threads;
    __shared__ float values[T * K];
    __shared__ std::uint32_t ids[T * K];
    const unsigned t = threadIdx.x, row = blockIdx.x, segment = blockIdx.y;
    row_ops::RegTopList<K> list;
    top.scan(row, segment, t, list);
    // Writers [s, 2s) publish, readers [0, s) absorb; a level's writes never touch slots read at an earlier level.
    for (unsigned s = T / 2U; s > 0U; s >>= 1U) {
        if (t >= s && t < 2U * s) row_ops::TopOnePass::store(list, values + t * K, ids + t * K);
        __syncthreads();
        if (t < s) row_ops::TopOnePass::absorb(list, values + (t + s) * K, ids + (t + s) * K);
    }
    if (t == 0U) {
        const auto at = top.out_offset(row, segment, K);
        row_ops::TopOnePass::store(list, top.out_values + at, top.out_ids + at);
    }
}

namespace detail {
template <unsigned K>
inline bool launch_fused_top_if(unsigned k, unsigned rows, const FusedTop& top, hipStream_t stream) {
    if (k != K) return false;
    hipLaunchKernelGGL((fused_top_kernel<K>), dim3(rows, top.segments), dim3(FusedTop::threads), 0, stream, top);
    return true;
}

template <unsigned... I>
inline hipError_t launch_fused_top(std::integer_sequence<unsigned, I...>, unsigned k, unsigned rows,
                                   const FusedTop& top, hipStream_t stream) {
    const bool launched = (launch_fused_top_if<I + 1U>(k, rows, top, stream) || ...);
    return launched ? hipGetLastError() : hipErrorInvalidValue;
}
}  // namespace detail

// k in [1, row_ops::kMaxTopK]. Output layout [rows][top.segments][k]; a caller with segments > 1 runs top.merge
// over `rows` elements afterwards.
inline hipError_t launch_fused_top(unsigned k, unsigned rows, const FusedTop& top, hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    if (top.segments == 0U || !top.image.geometry.valid() || top.image.hidden == 0U) return hipErrorInvalidValue;
    return detail::launch_fused_top(std::make_integer_sequence<unsigned, row_ops::kMaxTopK>{}, k, rows, top, stream);
}
#endif

}  // namespace strix::spec::dflash::shortlist

#undef STRIX_SHORTLIST_KERNEL_HD

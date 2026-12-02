#pragma once

#include "moe_core/grouped_decode_plan.hpp"
#include "moe_core/microscaled_r1.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <optional>

namespace strix::moe_core::microscaled_r1 {

inline constexpr unsigned kGroupedGateRows = 16U;
inline constexpr unsigned kGroupedDownRows = 4U;

template<packed::MatrixFormat Format, unsigned TopK>
inline bool fits_grouped_decode(const Args& args, unsigned rows, std::size_t activations) {
    constexpr auto geometry = kGeometry;
    return rows >= 2U && rows <= exec::kCohortTableMaxRows && fits<Format, TopK>(args) &&
           args.experts <= r1_route::kMaxUnionExperts &&
           std::uint64_t{rows} * TopK <= activations / args.intermediate &&
           gate_grid_launchable(args.intermediate, rows, TopK, geometry.gate_columns, kBlockThreads,
                                kBackendGridLimits) &&
           down_grid_launchable(args.hidden, grouped_decode::slices(rows, kGroupedDownRows), geometry.down_columns,
                                kBlockThreads, kBackendGridLimits);
}

namespace detail {

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

// Each band addresses its part of the one activation image shared by both grids.
template<unsigned TopK>
__device__ __forceinline__ Args grouped_row_band(const Args& args, unsigned first) {
    auto band = rows_chunk<TopK>(args, first);
    band.activation += row_offsets<TopK>(first, args.hidden, args.intermediate).activation;
    return band;
}

// The first live assignment for an expert owns its gate work within the band.
// Each wave ballots a coalesced piece of the routed rows, including replayed
// duplicate slots. No descriptor has to survive this launch.
template<packed::MatrixFormat Format, unsigned TopK, class Entry = EntryComplete>
__global__ __launch_bounds__(kThreads) void gate_grouped_decode(Args args, unsigned rows) {
    enter<Entry>();
    constexpr unsigned assignments = kGroupedGateRows * TopK;
    constexpr unsigned words = (assignments + kWarp - 1U) / kWarp;
    const unsigned first = blockIdx.y / assignments * kGroupedGateRows;
    const unsigned anchor = blockIdx.y % assignments;
    args = grouped_row_band<TopK>(args, first);
    const unsigned live = min(rows - first, kGroupedGateRows) * TopK;
    const unsigned expert = args.ids[anchor];
    if (expert >= args.experts || (args.failure && args.failure[anchor / TopK] != 0U)) return;

    __shared__ unsigned matches[words];
    const unsigned lane = threadIdx.x % kWarp;
    for (unsigned word = threadIdx.x / kWarp; word < words; word += kWarps) {
        const unsigned a = word * kWarp + lane;
        const unsigned bits = wave_ballot(a < live && args.ids[a] == expert &&
                                          (!args.failure || args.failure[a / TopK] == 0U));
        if (lane == 0U) matches[word] = bits;
    }
    __syncthreads();

    const unsigned anchor_word = anchor / kWarp;
    for (unsigned word = 0; word < anchor_word; ++word)
        if (matches[word] != 0U) return;
    if ((matches[anchor_word] & ((1U << (anchor % kWarp)) - 1U)) != 0U) return;

    unsigned mask[words];
#pragma unroll
    for (unsigned word = 0; word < words; ++word) mask[word] = matches[word];
    constexpr unsigned columns = kGeometry.gate_columns;
    if (union_assignment_count(mask) <= 2U)
        gate_up_union_expert<Format, TopK, columns, 2U, false>(args, expert, mask);
    else
        gate_up_union_expert<Format, TopK, columns, 4U, false>(args, expert, mask);
}

template<packed::MatrixFormat Format, unsigned TopK, class Entry = EntryComplete>
__global__ __launch_bounds__(kThreads) void down_grouped_decode(Args args, unsigned rows) {
    enter<Entry>();
    const unsigned first = blockIdx.y * kGroupedDownRows;
    const auto band = grouped_row_band<TopK>(args, first);
    down_union_body<Format, TopK, kGroupedDownRows, kGeometry.down_columns, true>(
        band, min(rows - first, kGroupedDownRows), nullptr);
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

}  // namespace detail

template<packed::MatrixFormat Format, unsigned TopK>
inline VerifyUnionError launch_grouped_decode(const Args& args, unsigned rows, std::size_t activations,
                                              VerifyUnionStream stream) {
    if (!fits_grouped_decode<Format, TopK>(args, rows, activations)) return kVerifyUnionInvalid;
    constexpr auto geometry = kGeometry;
    constexpr auto threads = detail::kThreads;
    const auto gate = dim3(gate_blocks(args.intermediate, geometry.gate_columns), rows * TopK);
    const auto down = dim3(down_blocks(args.hidden, geometry.down_columns),
                           grouped_decode::slices(rows, kGroupedDownRows));
#if defined(__HIPCC__)
    const unsigned gate_stage =
        std::max(union_stage_bytes<Format, 2U>(args.hidden), union_stage_bytes<Format, 4U>(args.hidden));
    detail::gate_grouped_decode<Format, TopK><<<gate, threads, gate_stage, stream>>>(args, rows);
    if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
    detail::down_grouped_decode<Format, TopK><<<down, threads, 0U, stream>>>(args, rows);
    return verify_union_last_error();
#else
    namespace step = cuda_core::resident_tail;
    if (const auto status = step::launch_variants(detail::gate_grouped_decode<Format, TopK, EntryComplete>,
                                                 detail::gate_grouped_decode<Format, TopK, EntryPdl>,
                                                 gate, threads, 0U, stream, args, rows);
        status != cudaSuccess) return status;
    return step::launch_variants(
        detail::down_grouped_decode<Format, TopK, EntryComplete>, detail::down_grouped_decode<Format, TopK, EntryPdl>,
        down, threads, 0U, stream, args, rows);
#endif
}

}  // namespace strix::moe_core::microscaled_r1

namespace strix::moe_core::grouped_decode {

template<unsigned TopK>
[[nodiscard]] inline std::optional<microscaled_r1::VerifyUnionError> try_launch(
    weight::microscaled::MatrixFormat format, unsigned rows, const microscaled_r1::Args& args,
    std::size_t activations, microscaled_r1::VerifyUnionStream stream) {
#if defined(__HIPCC__)
    constexpr bool hip = true;
#else
    constexpr bool hip = false;
#endif
    if (!admit_packed_rows(rows, hip, packed_rows_mode())) return std::nullopt;
    using enum weight::microscaled::MatrixFormat;
    using microscaled_r1::fits_grouped_decode;
    using microscaled_r1::launch_grouped_decode;
    if (format == nvfp4 && fits_grouped_decode<nvfp4, TopK>(args, rows, activations))
        return launch_grouped_decode<nvfp4, TopK>(args, rows, activations, stream);
    if (format == mxfp8 && fits_grouped_decode<mxfp8, TopK>(args, rows, activations))
        return launch_grouped_decode<mxfp8, TopK>(args, rows, activations, stream);
    return std::nullopt;
}

}  // namespace strix::moe_core::grouped_decode
#endif

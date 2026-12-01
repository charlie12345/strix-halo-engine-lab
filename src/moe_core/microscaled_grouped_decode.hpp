#pragma once

#include "moe_core/grouped_decode_plan.hpp"
#include "moe_core/microscaled_r1.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <optional>

namespace strix::moe_core::microscaled_r1 {

// CUDA keeps packed weights in shared memory for expert tiles spanning
// multiple input batches. One gate column per warp leaves room for both
// projections, including their scales. HIP stages the inputs instead.
inline constexpr auto kGroupedDecodeGeometry =
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    kVerifyUnionGeometry<8U>;
#else
    kVerifyUnionGeometry<4U>;
#endif

struct GroupedDecodeWorkspace {
    device_grouped::CsrTables csr;
    unsigned* tile_count;
    unsigned tile_capacity;
    std::span<unsigned> planner;
    std::span<float> projection_scratch;  // raw arena shared with the grouped prefill path
    std::size_t activations;
};

template<packed::MatrixFormat Format, unsigned Experts, unsigned TopK>
inline bool fits_grouped_decode(const Args& a, unsigned rows, const GroupedDecodeWorkspace& w) {
    using Planner = grouped_decode::Planner<Experts, TopK>;
    const auto tiles = grouped_decode::tile_capacity(rows, TopK, Experts);
    const auto assignments = std::uint64_t{rows} * TopK;
    const auto& c = w.csr;
    constexpr auto geometry = kGroupedDecodeGeometry;
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    if (cuda_union_stage_bytes<Format>(a.hidden, 2U * geometry.gate_columns) == 0U ||
        cuda_union_stage_bytes<Format>(a.intermediate, geometry.down_columns) == 0U) return false;
#endif
    return a.experts == Experts && rows >= 2U && assignments <= 65535U && fits<Format, TopK>(a) && tiles != 0U &&
           tiles <= w.tile_capacity && c.offsets && c.touched && c.experts && c.begins && c.rows && c.slots &&
           w.tile_count && w.planner.size_bytes() >= Planner::scratch_bytes(rows) &&
           assignments <= w.activations / a.intermediate &&
           assignments <= w.projection_scratch.size_bytes() / sizeof(std::uint16_t) / a.hidden &&
           grid_launchable(gate_blocks(a.intermediate, geometry.gate_columns), tiles, kBlockThreads,
                           kBackendGridLimits) &&
           grid_launchable(gate_blocks(a.hidden, geometry.down_columns), tiles, kBlockThreads, kBackendGridLimits);
}

namespace detail {

template<unsigned TopK>
struct CsrAssignments {
    const unsigned* rows;
    const unsigned* slots;
    unsigned remaining;

    __device__ unsigned size() const { return remaining; }

    template<unsigned Inputs>
    __device__ unsigned take(unsigned (&taken)[Inputs]) {
        const unsigned count = min(remaining, Inputs);
#pragma unroll
        for (unsigned i = 0; i < Inputs; ++i) {
            taken[i] = i < count ? rows[i] * TopK + slots[i] : 0U;
        }
        rows += count;
        slots += count;
        remaining -= count;
        return count;
    }
};

inline constexpr unsigned kGroupedCombineThreads = 128U;

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

template<packed::MatrixFormat Format, unsigned TopK, bool Gate>
__global__ __launch_bounds__(kThreads)
void project_grouped_decode(Args args, grouped_decode::Routes routes, std::uint16_t* down_codes,
                            [[maybe_unused]] bool overlap) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    cuda_core::resident_tail::enter_if(overlap);
#endif
    const unsigned index = blockIdx.y;
    if (index >= *routes.tile_count) return;
    const auto tile = grouped_decode::tile(routes, index);
    const CsrAssignments<TopK> assignments{tile.rows, tile.slots, tile.count};
    const auto project = [&]<unsigned Inputs>() {
        if constexpr (Gate) {
            project_grouped_gate_up<Format, TopK, kGroupedDecodeGeometry.gate_columns, Inputs, true>(
                args, tile.expert, assignments);
        } else {
            constexpr unsigned columns = kGroupedDecodeGeometry.down_columns;
            const unsigned col = gate_first_column(blockIdx.x, threadIdx.x / kWarp, columns);
            if (col >= args.hidden) return;
            const unsigned rest = static_cast<unsigned>(args.hidden - col), live = rest < columns ? rest : columns;
            const unsigned lane = threadIdx.x % kWarp;
            project_grouped_down<Format, columns, Inputs, true>(
                args, tile.expert, col, live, lane, assignments,
                [&](unsigned assignment, const float (&projected)[columns]) {
                    auto* destination = down_codes + std::size_t{assignment} * args.hidden + col;
#pragma unroll
                    for (unsigned i = 0; i < columns; ++i) {
                        if (i < live) destination[i] = scalar::bf16_encode(projected[i]);
                    }
                });
        }
    };
    if (tile.count <= 2U) project.template operator()<2U>();
    else project.template operator()<4U>();
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

template<unsigned TopK>
__global__ void finish_grouped_decode(Args args, const std::uint16_t* down_codes, [[maybe_unused]] bool overlap) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    cuda_core::resident_tail::enter_if(overlap);
#endif
    static_assert(TopK <= kGroupedCombineThreads);
    const unsigned row = blockIdx.y;
    if (args.failure && args.failure[row] != 0U) return;
    const auto row_args = rows_chunk<TopK>(args, row);
    __shared__ unsigned slots[TopK], valid;
    __shared__ float weights[TopK];
    // Order the routes once per output block, including ties on repeated expert IDs.
    const unsigned slot = threadIdx.x;
    if (slot < TopK) {
        const auto expert = row_args.ids[slot];
        const auto rank = StableExpertRank{}.template position<TopK>(row_args, slot, expert);
        slots[rank] = slot;
        weights[rank] = row_args.weights[slot];
        if (rank == TopK - 1U) valid = expert < args.experts;
    }
    __syncthreads();
    const unsigned col = blockIdx.x * kGroupedCombineThreads + threadIdx.x;
    if (!valid || col >= args.hidden) return;
    const auto* row_codes = down_codes + std::size_t{row} * TopK * args.hidden + col;
    float result = 0.0F;
#pragma unroll
    for (unsigned rank = 0; rank < TopK; ++rank) {
        const auto code = row_codes[std::size_t{slots[rank]} * args.hidden];
        const auto projection = scalar::u2f(std::uint32_t{code} << 16U);
        result = __fadd_rn(result, __fmul_rn(weights[rank], projection));
    }
    args.output[std::size_t{row} * args.hidden + col] = combine::rounded_bf16<false>(result);
}

}  // namespace detail

template<packed::MatrixFormat Format, unsigned Experts, unsigned TopK>
inline VerifyUnionError launch_grouped_decode(const Args& args, unsigned rows, const GroupedDecodeWorkspace& w,
                                              VerifyUnionStream stream) {
    if (!fits_grouped_decode<Format, Experts, TopK>(args, rows, w)) return kVerifyUnionInvalid;
    const grouped_decode::Routes routes{args.ids, args.failure, w.csr, w.tile_count};
    if (const auto status = grouped_decode::enqueue_plan<Experts, TopK>(routes, rows, w.planner.data(), stream);
        status != kVerifyUnionSuccess) return status;

    constexpr auto geometry = kGroupedDecodeGeometry;
    const auto tiles = grouped_decode::tile_capacity(rows, TopK, Experts);
    unsigned gate_stage = 0U, down_stage = 0U;
#if defined(__HIPCC__)
    gate_stage = std::max(union_stage_bytes<Format, 2U>(args.hidden), union_stage_bytes<Format, 4U>(args.hidden));
#elif defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    gate_stage = cuda_union_stage_bytes<Format>(args.hidden, 2U * geometry.gate_columns);
    down_stage = cuda_union_stage_bytes<Format>(args.intermediate, geometry.down_columns);
#endif
    const auto gate = dim3(gate_blocks(args.intermediate, geometry.gate_columns), tiles);
    const auto down = dim3(gate_blocks(args.hidden, geometry.down_columns), tiles);
    auto* down_codes = reinterpret_cast<std::uint16_t*>(w.projection_scratch.data());
    constexpr unsigned threads = detail::kGroupedCombineThreads;
    const auto combine = dim3(1U + (args.hidden - 1U) / threads, rows);
#if defined(__HIPCC__)
    detail::project_grouped_decode<Format, TopK, true><<<gate, detail::kThreads, gate_stage, stream>>>(
        args, routes, down_codes, false);
    if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
    detail::project_grouped_decode<Format, TopK, false><<<down, detail::kThreads, down_stage, stream>>>(
        args, routes, down_codes, false);
    if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
    detail::finish_grouped_decode<TopK><<<combine, threads, 0, stream>>>(args, down_codes, false);
    return verify_union_last_error();
#else
    namespace step = cuda_core::resident_tail;
    if (const auto status = step::launch_step(detail::project_grouped_decode<Format, TopK, true>,
            gate, detail::kThreads, gate_stage, stream, args, routes, down_codes);
        status != cudaSuccess) return status;
    if (const auto status = step::launch_step(detail::project_grouped_decode<Format, TopK, false>,
            down, detail::kThreads, down_stage, stream, args, routes, down_codes);
        status != cudaSuccess) return status;
    return step::launch_step(detail::finish_grouped_decode<TopK>, combine, threads, 0, stream, args, down_codes);
#endif
}

}  // namespace strix::moe_core::microscaled_r1

namespace strix::moe_core::grouped_decode {

template<unsigned Experts, unsigned TopK>
[[nodiscard]] inline bool admit(weight::microscaled::MatrixFormat format, unsigned rows, const microscaled_r1::Args& args,
                                const microscaled_r1::GroupedDecodeWorkspace& scratch) {
    using enum weight::microscaled::MatrixFormat;
    if (rows < kMinRows || rows > exec::kCohortTableMaxRows || !selected()) return false;
    using microscaled_r1::fits_grouped_decode;
    if (format == nvfp4) return fits_grouped_decode<nvfp4, Experts, TopK>(args, rows, scratch);
    if (format == mxfp8) return fits_grouped_decode<mxfp8, Experts, TopK>(args, rows, scratch);
    return false;
}

template<unsigned Experts, unsigned TopK>
[[nodiscard]] inline std::optional<microscaled_r1::VerifyUnionError> try_launch(
    weight::microscaled::MatrixFormat format, unsigned rows, const microscaled_r1::Args& args,
    const microscaled_r1::GroupedDecodeWorkspace& scratch, microscaled_r1::VerifyUnionStream stream) {
    if (!admit<Experts, TopK>(format, rows, args, scratch)) return std::nullopt;
    using enum weight::microscaled::MatrixFormat;
    using microscaled_r1::launch_grouped_decode;
    if (format == nvfp4) return launch_grouped_decode<nvfp4, Experts, TopK>(args, rows, scratch, stream);
    return launch_grouped_decode<mxfp8, Experts, TopK>(args, rows, scratch, stream);
}

}  // namespace strix::moe_core::grouped_decode
#endif

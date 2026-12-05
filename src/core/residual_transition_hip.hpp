#pragma once

// HIP body of the residual transition (residual_mix::TransitionArgs, contract and admission in core/residual_mix.hpp;
// the CUDA body is cuda/core/mix_cuda_transition.cuh). Its own header so that only a binder instantiates the kernel:
// the readout's mix_rows body, the RMS bf16 traits and the add expression come from the shared homes.
#if !defined(__HIPCC__)
#error "core/residual_transition_hip.hpp is the HIP body; include core/residual_mix.hpp for the contract"
#endif

#include "core/residual_mix.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "ops/norm/row_reduction.hpp"
#include "strix/exec/route_counters.hpp"

#include <optional>

namespace strix::core::residual_mix {
namespace detail {

// HIP body of TransitionArgs (admission: hip_transition_admits). One block in the paired-bank geometry of launch_mix
// for one row (kPairedBankThreads x bank_count threads, bank_count >= 2):
//   prologue  the AddArgs expression (__fadd_rn, then bf16_round when round_bf16) for every element, all operands read
//             (block barrier) before any store to the current bank, then a block barrier (the readout reads it back through the workgroup fence);
//   readout   mix_rows (one row), the incumbent paired-bank body (register form for width <= kMixRegisterWidth);
//   epilogue  per normed query, the register form of rmsnorm_strided_kernel<Bf16ScaleSqrtDivTraits, 256> (the
//             enqueue_rms_bf16_rows parallel leaf) at virtual lane y * kPairedBankThreads + x: the same lane chains,
//             weights, 256-lane LDS halving tree, factor and output expression.
inline constexpr unsigned kTransitionNormLanes = 256;
inline constexpr unsigned kTransitionNormRegs = kTransitionMaxWidth / kTransitionNormLanes;
inline constexpr unsigned kTransitionAddRegs = kTransitionMaxWidth / (2U * kPairedBankThreads);

template <bool Normalized>
static __global__ void __launch_bounds__(kPairedBankThreads * kMaxBanks) transition(TransitionArgs args) {
    using Traits = ops::norm::Bf16ScaleSqrtDivTraits;
    __shared__ float scratch[kPairedBankThreads * kMaxBanks];
    __shared__ float inverse[kMaxBanks];
    __shared__ float probability[kMaxQueries][kMaxBanks];
    static_assert(kTransitionNormLanes <= kPairedBankThreads * kMaxBanks);
    const unsigned threads = blockDim.x * blockDim.y;
    const unsigned lane = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned width = args.mix.width;
    // Row blockIdx.x of the launch (rows > 1: prefill chunks; admission keeps the prologue to one row). Every row runs
    // the one-row body on its own [width] slices, so its bits do not depend on the row count or its place in the grid.
    const unsigned row = blockIdx.x;
    const std::size_t base = std::size_t{row} * width;
    if (args.add.lhs != nullptr) {
        // The contract lets the add operands alias any image, a shifted window of the current bank included, so every
        // operand is read before any store: the block's sums stay in registers across a barrier, then are stored.
        // threads >= 2 x kPairedBankThreads (admission: bank_count >= 2) covers width <= kTransitionMaxWidth.
        float sums[kTransitionAddRegs];
#pragma unroll
        for (unsigned k = 0; k < kTransitionAddRegs; ++k) {
            const unsigned i = lane + k * threads;
            sums[k] = 0.0F;
            if (i < width) {
                const float sum = __fadd_rn(args.add.lhs[i], args.add.rhs[i]);
                sums[k] = args.add.round_bf16 ? gi::bf16_round(sum) : sum;
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned k = 0; k < kTransitionAddRegs; ++k) {
            const unsigned i = lane + k * threads;
            if (i < width) args.add.output[i] = sums[k];
        }
        __syncthreads();
    }
    mix_rows<Normalized, true>(args.mix, row, gridDim.x, scratch, inverse, probability);
    const bool norm_lane = lane < kTransitionNormLanes;
    for (unsigned q = 0; q < args.mix.query_count; ++q) {
        const TransitionNorm& norm = args.norm[q];
        if (norm.output == nullptr) continue;  // the same for every thread of the block
        const float* raw = args.mix.output[q] + base;
        float v[kTransitionNormRegs], weight[kTransitionNormRegs];
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            v[k] = norm_lane && i < width ? raw[i] : 0.0F;
        }
        float squares = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            if (norm_lane && i < width)
                squares = ops::norm::square_step<ops::norm::square_form_of<Traits>()>(squares, v[k]);
        }
        // Branch-free gain loads (index clamped into the row, then a select; without a gain the raw row's bytes are
        // read and dropped): a load under a condition waits for its own round trip before the next is issued.
        const bool has_gain = norm.gain != nullptr;
        const auto* const gain = has_gain ? norm.gain : reinterpret_cast<const std::uint16_t*>(raw);
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            const float x = Traits::load(gain, 0, i < width ? i : width - 1U);
            weight[k] = has_gain && norm_lane && i < width ? x : 1.0F;
        }
        const float sum = ops::norm::lds_halving_sum_lanes<kTransitionNormLanes>(scratch, squares, lane);
        const float factor = Traits::inv_sqrt(sum / static_cast<float>(width) + args.norm_epsilon);
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            if (norm_lane && i < width)
                ops::norm::rmsnorm_emit<Traits>(norm.gain, 0, norm.output + base, 0, ops::norm::NoStore{}, i, v[k],
                                                factor, weight[k]);
        }
    }
}

// The epilogue of transition<> for one normed query, run by ONE block of kPairedBankThreads threads (the producer
// block of a ReadoutTail): thread x holds virtual lanes x and x + kPairedBankThreads of the 256-lane form, each with
// the transition's lane chain (square_step over i = lane + k * 256). The first level of the 256-lane LDS halving tree
// (s[l] + s[l + 128]) is the in-register sum of the two virtual lanes; the remaining levels are
// lds_halving_sum_lanes<kPairedBankThreads>, the same pairs in the same order. Factor and output expression are the
// transition's, so every stored bit equals launch_transition's normalized image of the same raw row.
__device__ __forceinline__ void transition_norm_one_block(const float* raw, const TransitionNorm& norm, unsigned width,
                                                          float epsilon) {
    using Traits = ops::norm::Bf16ScaleSqrtDivTraits;
    constexpr unsigned kHalves = kTransitionNormLanes / kPairedBankThreads;
    static_assert(kHalves == 2U, "the first tree level is one in-register add");
    __shared__ float scratch[kPairedBankThreads];
    __syncthreads();  // the readout's stores of `raw` (this block) are complete
    float v[kHalves][kTransitionNormRegs];
    float squares[kHalves];
#pragma unroll
    for (unsigned h = 0; h < kHalves; ++h) {
        const unsigned lane = threadIdx.x + h * kPairedBankThreads;
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            v[h][k] = i < width ? raw[i] : 0.0F;
        }
        squares[h] = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            if (i < width) squares[h] = ops::norm::square_step<ops::norm::square_form_of<Traits>()>(squares[h], v[h][k]);
        }
    }
    const float sum = ops::norm::lds_halving_sum_lanes<kPairedBankThreads>(scratch, squares[0] + squares[1],
                                                                            threadIdx.x);
    const float factor = Traits::inv_sqrt(sum / static_cast<float>(width) + epsilon);
#pragma unroll
    for (unsigned h = 0; h < kHalves; ++h) {
        const unsigned lane = threadIdx.x + h * kPairedBankThreads;
#pragma unroll
        for (unsigned k = 0; k < kTransitionNormRegs; ++k) {
            const unsigned i = lane + k * kTransitionNormLanes;
            if (i < width) {
                const float weight = norm.gain ? Traits::load(norm.gain, 0, i) : 1.0F;
                ops::norm::rmsnorm_emit<Traits>(norm.gain, 0, norm.output, 0, ops::norm::NoStore{}, i, v[h][k], factor,
                                                weight);
            }
        }
    }
}

}  // namespace detail

// ReadoutTail's `After` for a readout whose consumer is the layer-input RMS (the pass-0 read+norm site): the last block
// stores the normalized image of the readout row that launch_transition(norm = {gain, output}) would store.
// Admission: tail_readout_norm_admits.
struct TransitionNormAfter {
    TransitionNorm norm{};
    float epsilon{};
    __device__ void operator()(const MixArgs& mix) const {
        if (norm.output != nullptr) detail::transition_norm_one_block(mix.output[0], norm, mix.width, epsilon);
    }
};

// The readout shapes whose transition epilogue TransitionNormAfter reproduces: a ReadoutTail readout (tail_readout_admits)
// of one query, the width range try_launch_residual_read_norm binds, a BF16 gain and no quantized image.
[[nodiscard]] inline bool tail_readout_norm_admits(const MixArgs& mix, const TransitionNorm& norm) {
    return tail_readout_admits(mix) && mix.query_count == 1U && mix.width > detail::kTransitionNormLanes &&
           mix.width <= kTransitionMaxWidth && norm.output != nullptr && !norm.codes && !norm.deltas && !norm.sums;
}

// One launch for the add -> bank readout -> layer-input RMS chain of args.mix.rows token rows (one block per row; the
// add prologue for one row only): every image the launch_add, launch_mix and enqueue_rms_bf16_rows (parallel) leaves
// store, with their bits (HIP transition fixture).
inline Error launch_transition(const TransitionArgs& args, Stream stream) {
    if (!hip_transition_admits(args) || args.mix.rows > detail::kGridLimit) return invalid_value;
    const dim3 threads(detail::kPairedBankThreads, args.mix.bank_count);
    if (args.mix.normalized) detail::transition<true><<<args.mix.rows, threads, 0, stream>>>(args);
    else detail::transition<false><<<args.mix.rows, threads, 0, stream>>>(args);
    return detail::last_error();
}

// Make the incumbent readout descriptor, then bind each query's wide BF16
// RMS epilogue. A narrow row has a different standalone RMS reduction. current holds 1..max_rows rows of width
// (a prefill chunk binds its rows: one block per row, the same per-row bits).
inline std::optional<Error> try_launch_residual_read_norm(
    std::span<const ConstRows> previous, ConstRows current, ConstRows queries, std::span<const MutableRows> raw,
    std::span<const MutableRows> normalized, std::span<const std::uint16_t* const> gains,
    unsigned width, float read_epsilon, float norm_epsilon, Stream stream, unsigned max_rows = 1U) {
    if (width <= detail::kTransitionNormLanes || current.empty() || current.size() % width != 0U ||
        current.size() / width > std::min(max_rows, detail::kGridLimit) || previous.empty() ||
        normalized.size() != raw.size() || gains.size() != raw.size()) return std::nullopt;
    TransitionArgs args{};
    if (!bind_residual_read(args.mix, previous, current, queries, raw, width, max_rows, read_epsilon))
        return std::nullopt;
    args.norm_epsilon = norm_epsilon;
    for (std::size_t q = 0; q < raw.size(); ++q) {
        if (normalized[q].size() != current.size()) return std::nullopt;
        args.norm[q] = {gains[q], normalized[q].data()};
    }
    if (!hip_transition_admits(args)) return std::nullopt;
    const auto status = launch_transition(args, stream);
    if (status == hipSuccess) {
        exec::record_fusion_site(exec::FusionSite::read_norm);
        exec::record_fusion_site(exec::FusionSite::read_norm_queries, raw.size());
    }
    return status;
}

}  // namespace strix::core::residual_mix

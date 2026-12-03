#pragma once

#include "core/f16_tile_gemm.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/lowprec/grouped_decode.hpp"

namespace strix::moe_core::grouped_microscaled::register_wmma {

namespace gemm = core::f16_tile_gemm;
namespace ops = attn_core::tile;

inline constexpr unsigned kThreads = 128U;
inline constexpr unsigned kWaveThreads = 32U;
inline constexpr unsigned kSparseWorkgroupWaves = kThreads / kWaveThreads;

// Compare the workgroup and lookahead at the same grouped BF16 identity.
inline bool sparse_workgroup() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SPARSE_WORKGROUP", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool sparse_device() {
    const auto& device = hip::arch::detail::current_device_caps();
    return lowprec::hip_register_decode_capability(device.arch).register_wmma;
}

// A zero crossover keeps production on the staged schedule until the
// workload is calibrated. The flag is the comparison arm at fixed geometry.
inline unsigned crossover() {
    static const unsigned rows = envcfg::flag("STRIX_HIP_MOE_REGISTER_WMMA", false, EnvFlagMatch::exact)
        ? envcfg::number<unsigned>("STRIX_HIP_MOE_REGISTER_MIN_ROWS", 0U, 0U, 65535U) : 0U;
    return rows >= kMinRegisterRowsPerExpert ? rows : 0U;
}

template <bool Sparse, class Weights>
__device__ __forceinline__ ops::Frag weight_fragment(const Weights& weights, const typename Weights::Tile16& tile,
                                                     const core::Nvfp4Bf16ScaleCache* cache) {
    std::uint32_t words[8];
    if constexpr (Sparse) core::decode_tile_bf16(weights, tile, words);
    else core::decode_tile_bf16(weights, tile, words, cache);
    return __builtin_bit_cast(ops::Frag, words);
}

// These rows are 16-byte aligned, which is enough for the two vector loads.
__device__ __forceinline__ gemm::Frag direct_fragment(const gemm::U4* row, unsigned k) {
    struct Pair { gemm::U4 lo, hi; };
    if (!row) return {};
    return __builtin_bit_cast(gemm::Frag, Pair{row[k / 8U], row[k / 8U + 1U]});
}

inline constexpr unsigned kDecodeStageVectors = kRegisterDecodeStageK / 8U;
using DecodeStage = gemm::U4[kWavePanelRows][kDecodeStageVectors + 1U];

// The staged schedule shares an A-only K64 buffer across four waves.
// Sparse waves read A directly and have independent columns and accumulators.
// Both schedules consume two N16 weight fragments per wave.
// Each decoded B feeds one or both M16 accumulators before it is discarded.
// For gate/up the two fragments describe matching columns of the two weights,
// so their original accumulator bits can go straight into the activation.
template <unsigned RowTiles, unsigned SparseWaves, class Tile>
__device__ __forceinline__ void project_decode(const Tile& tile, unsigned batch, unsigned first_row,
                                               unsigned lane, unsigned wave, DecodeStage* stages,
                                               const core::Nvfp4Bf16ScaleCache* cache) {
    static_assert(decltype(tile.weights)::kStageColumns == kRegisterDecodeStageK);
    constexpr bool paired = requires { tile.pair; };
    constexpr bool sparse = SparseWaves != 0U;
    constexpr bool sparse_workgroup = SparseWaves == kSparseWorkgroupWaves;
    static_assert(!sparse || RowTiles == 1U);
    static_assert(kSparseDecodeRows <= 16U);
    constexpr unsigned columns = sparse ? SparseWaves * kWaveThreads : gemm::kBN;
    const unsigned column = blockIdx.x * (paired ? columns / 2U : columns) +
                            wave * (paired ? 16U : 32U) + (lane & 15U);
    const unsigned second = column + (paired ? tile.shape.N / 2U : 16U);
    const auto& shape = tile.shape;
    const unsigned loader_row = sparse ? lane & 15U : threadIdx.x / kDecodeStageVectors;
    const unsigned loader_vector = sparse ? 0U : threadIdx.x % kDecodeStageVectors;
    const gemm::U4* input[RowTiles]{};
#pragma unroll
    for (unsigned m = 0; m < RowTiles; ++m) {
        auto row = first_row + 16U * m + loader_row;
        if (row < shape.rows) {
            if constexpr (requires { tile.rows; }) row = tile.rows(row);
            input[m] = reinterpret_cast<const gemm::U4*>(shape.a16 + std::size_t{row} * shape.a_row) + loader_vector;
        }
    }

    constexpr bool lookahead = sparse_workgroup && decltype(tile.weights)::kNvfp4;
    const bool upper = lane >= 16U;
    const unsigned weight_column = upper ? second : column;
    auto ready = tile.weights.load_tile64(weight_column, 0U);
    ops::Acc acc0[RowTiles]{}, acc1[RowTiles]{};
    for (unsigned stage_k = 0U; stage_k < shape.K; stage_k += kRegisterDecodeStageK) {
        auto current = ready;
        // The publish barrier also retires readers of the other half. The
        // next iteration writes that half while this one is still in use.
        const unsigned half_stage = (stage_k / kRegisterDecodeStageK) & 1U;
        if constexpr (!sparse) {
            auto& stage = stages[half_stage];
#pragma unroll
            for (unsigned m = 0; m < RowTiles; ++m)
                stage[16U * m + loader_row][loader_vector] = input[m] ? input[m][stage_k / 8U] : gemm::U4{};
            __syncthreads();
        }

        const auto step = [&](unsigned k, bool prefetch) {
            // The instruction expects both halves of a wave to carry the
            // same B. Generate one column on each half, then swap to form
            // the two replicated fragments without a duplicate decode.
            // Issue the A load before the next B tile so waiting for A at
            // the current WMMA need not drain the new B reads.
            gemm::Frag prefetched_a;
            if constexpr (lookahead) prefetched_a = direct_fragment(input[0], stage_k + k);
            const auto fragment = current.take_fragment(k / 16U);
            const auto mine = __builtin_bit_cast(gemm::Frag, weight_fragment<sparse>(tile.weights, fragment, cache));
            // Issue the next packed run while the current stage still has
            // lane exchange and WMMA work to retire.
            if (prefetch && stage_k + kRegisterDecodeStageK < shape.K)
                ready = tile.weights.load_tile64(weight_column, stage_k + kRegisterDecodeStageK);
            gemm::Frag peer;
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i)
                peer[i] = STRIX_HIP_EXCHANGE16(mine[i], mine[i], false, false);
            const auto weight0 = __builtin_bit_cast(ops::Frag, upper ? peer : mine);
            const auto weight1 = __builtin_bit_cast(ops::Frag, upper ? mine : peer);
#pragma unroll
            for (unsigned m = 0; m < RowTiles; ++m) {
                gemm::Frag a;
                if constexpr (lookahead) a = prefetched_a;
                else if constexpr (sparse) a = direct_fragment(input[m], stage_k + k);
                else a = gemm::detail::fragment(reinterpret_cast<const std::uint32_t*>(
                    &stages[half_stage][16U * m + (lane & 15U)][k / 8U]));
                const auto activation = __builtin_bit_cast(ops::Frag, a);
                acc0[m] = ops::mma<ops::Operand::bf16>(activation, weight0, acc0[m]);
                acc1[m] = ops::mma<ops::Operand::bf16>(activation, weight1, acc1[m]);
            }
        };
        if constexpr (lookahead) {
            // NVFP4 has half the code VGPRs of MXFP8 per K64. Only NVFP4
            // keeps the next K64 run live for most of the current stage.
            step(0U, true);
#pragma unroll 1
            for (unsigned k = 16U; k < kRegisterDecodeStageK; k += 16U) step(k, false);
        } else {
#pragma unroll 1
            for (unsigned k = 0U; k < kRegisterDecodeStageK - 16U; k += 16U) step(k, false);
            step(kRegisterDecodeStageK - 16U, true);
        }
    }

    // The sparse admission caps the source rows of every expert panel.
    // Leave the upper accumulators to WMMA and omit their dead store code.
    constexpr unsigned stores_per_lane = sparse_workgroup ? (kSparseDecodeRows + 1U) / 2U : 8U;
#pragma unroll
    for (unsigned m = 0; m < RowTiles; ++m)
        for (unsigned i = 0; i < stores_per_lane; ++i) {
            const unsigned row = first_row + 16U * m + 2U * i + (lane >> 4U);
            if (row >= shape.rows) continue;
            if constexpr (paired) {
                tile.pair.put(row, column, acc0[m][i], acc1[m][i]);
            } else {
                tile.store.put(batch, row, column, acc0[m][i]);
                tile.store.put(batch, row, second, acc1[m][i]);
            }
        }
}

template <class Binding, unsigned SparseWaves = 0U>
__global__ __launch_bounds__(SparseWaves != 0U ? SparseWaves * kWaveThreads : kThreads)
void kernel(typename Binding::Args descriptors) {
    const unsigned batch = blockIdx.z;
    if (!Binding::active(descriptors, batch)) return;
    const auto tile = Binding::bind(descriptors, batch);
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = SparseWaves == 1U ? 0U : threadIdx.x >> 5U;
    if constexpr (SparseWaves != 0U) {
        project_decode<1U, SparseWaves>(tile, batch, 0U, lane, wave, nullptr, nullptr);
    } else {
        const core::Nvfp4Bf16ScaleCache* cache = nullptr;
        if constexpr (decltype(tile.weights)::kNvfp4) {
            if (descriptors.nvfp4_scales)
                cache = descriptors.nvfp4_scales + descriptors.descriptor_experts[batch];
        }
        __shared__ DecodeStage stages[2];
        for (unsigned first = 0U; first < tile.shape.rows; first += kWavePanelRows) {
            if (wave_row_tiles(tile.shape.rows, first / kWavePanelRows) == 2U)
                project_decode<2U, 0U>(tile, batch, first, lane, wave, stages, cache);
            else
                project_decode<1U, 0U>(tile, batch, first, lane, wave, stages, cache);
            // Both panel forms start by writing half zero. With an odd number
            // of K64 stages it is the half still being read by other waves.
            if (first + kWavePanelRows < tile.shape.rows && (tile.shape.K / kRegisterDecodeStageK) % 2U != 0U)
                __syncthreads();
        }
    }
}

// One worker handles every live panel for its expert and column slice.
template <class Binding, unsigned SparseWaves = 0U>
inline hipError_t launch_decode(const typename Binding::Args& args, hipStream_t stream) {
    constexpr unsigned columns = SparseWaves != 0U ? SparseWaves * kWaveThreads : gemm::kBN;
    constexpr unsigned threads = SparseWaves != 0U ? SparseWaves * kWaveThreads : kThreads;
    const dim3 grid(args.outputs / columns, 1U, args.count);
    STRIX_HIP_LAUNCH(Rdna3Layout, kernel<Binding, SparseWaves><<<grid, threads, 0, stream>>>(args));
    return hipGetLastError();
}

}  // namespace strix::moe_core::grouped_microscaled::register_wmma

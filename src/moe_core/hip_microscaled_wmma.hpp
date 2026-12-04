#pragma once

#include "core/f16_tile_gemm.hpp"
#include "core/microscaled_pretile.hpp"
#include "core/microscaled_f16_staging.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/lowprec/grouped_decode.hpp"

#include <limits>
#include <type_traits>
#include <utility>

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

inline bool sparse_scale_cache() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SPARSE_SCALE_CACHE", false, EnvFlagMatch::exact);
    return enabled;
}

// An explicit STRIX_HIP_MOE_SPARSE_PRETILE wins; unset, the serve's single load-time decision
// (serve::hip_pretile_load, bound by the shared FAST default resolver) decides.
inline bool sparse_pretile() {
    static const int forced = ::strix::serve::explicit_switch(envcfg::text("STRIX_HIP_MOE_SPARSE_PRETILE"));
    return forced >= 0 ? forced == 1 : ::strix::serve::hip_pretile_load::enabled();
}

inline bool sparse_early_lookahead() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SPARSE_EARLY_LOOKAHEAD", false, EnvFlagMatch::exact);
    return enabled;
}

// A zero crossover keeps production on the staged schedule until the
// workload is calibrated. The flag is the comparison arm at fixed geometry.
inline unsigned crossover() {
    static const unsigned rows = envcfg::flag("STRIX_HIP_MOE_REGISTER_WMMA", false, EnvFlagMatch::exact)
        ? envcfg::number<unsigned>("STRIX_HIP_MOE_REGISTER_MIN_ROWS", 0U, 0U, 65535U) : 0U;
    return rows >= kMinRegisterRowsPerExpert ? rows : 0U;
}

template <bool Cached, class Weights>
__device__ __forceinline__ ops::Frag weight_fragment(const Weights& weights, const typename Weights::Tile16& tile,
                                                     const core::Nvfp4Bf16ScaleCache* cache) {
    std::uint32_t words[8];
    if constexpr (Cached) core::decode_tile_bf16(weights, tile, words, cache);
    else core::decode_tile_bf16(weights, tile, words);
    return __builtin_bit_cast(ops::Frag, words);
}

// E4M3FN scale bits map directly to normal binary16 after rebiasing.
// The existing decoder handles the E4M3 subnormal and reserved bytes.
__device__ __forceinline__ gemm::Frag fp16_weight_fragment(const core::microscaled_pretile::Nvfp4::Tile16& tile) {
    const unsigned byte = tile.scale_code;
    const auto scale_bits = byte >= 8U && byte < 127U
        ? static_cast<std::uint16_t>((byte << 7U) + 0x1C00U)
        : ops::to_f16(core::microscaled_pretile::Nvfp4::decode_scale(tile.scale_code));
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));
    const auto scale = __builtin_bit_cast(_Float16, scale_bits);
    std::uint32_t codes[2], words[8];
    __builtin_memcpy(codes, tile.codes, sizeof(codes));
    core::microscaled_f16::e2m1_pairs(codes[0], words);
    core::microscaled_f16::e2m1_pairs(codes[1], words + 4);
#pragma unroll
    for (unsigned i = 0U; i < 8U; ++i)
        words[i] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, words[i]) * Half2{scale, scale});
    return __builtin_bit_cast(gemm::Frag, words);
}

__device__ __forceinline__ gemm::U4 fp16_activation_chunk(gemm::U4 bf16) {
    gemm::U4 half;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        const float lo = __builtin_bit_cast(float, bf16[i] << 16U);
        const float hi = __builtin_bit_cast(float, bf16[i] & 0xFFFF0000U);
        half[i] = __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(lo, hi));
    }
    return half;
}

// These rows are 16-byte aligned, which is enough for the two vector loads.
__device__ __forceinline__ gemm::Frag direct_fragment(const gemm::U4* row, unsigned k) {
    struct Pair { gemm::U4 lo, hi; };
    if (!row) return {};
    return __builtin_bit_cast(gemm::Frag, Pair{row[k / 8U], row[k / 8U + 1U]});
}

inline constexpr unsigned kDecodeStageVectors = kRegisterDecodeStageK / 8U;
template<unsigned Rows>
using DecodeStage = gemm::U4[Rows][kDecodeStageVectors + 1U];

// Both LDS schedules broadcast K64 A to four waves. Each wave computes
// two N16 fragments, reusing decoded B across the two M16 accumulators where
// present. The short W13 schedule keeps adjacent gate/up columns in one
// fragment, while the incumbent pairs corresponding columns across fragments.
// SplitM 2 (Schedule::pretile_m128): two M64 halves of 4 waves share one N128 column panel. Half h decodes
// K16 fragments 2h and 2h+1 of each K64 run (the same weight_fragment words) into shared_b; both halves then
// run the incumbent exchange and WMMA order over all four, so each row keeps the pretile_m64 bits.
template<unsigned Waves>
using SharedWeights = gemm::Frag[Waves][kRegisterDecodeStageK / 16U][kWaveThreads];

template <unsigned RowTiles, unsigned SparseWaves, bool Cached, bool Pretiled, bool Early,
          bool Interleaved, bool SharedA, unsigned StageRows = Interleaved ? 16U : kWavePanelRows, bool Fp16 = false,
          unsigned SplitM = 1U, class Tile>
__device__ __forceinline__ void project_decode(const Tile& tile, unsigned batch, unsigned first_row,
                                               unsigned lane, unsigned wave, unsigned panel,
                                               std::type_identity_t<DecodeStage<StageRows>>* stages,
                                               const core::Nvfp4Bf16ScaleCache* cache,
                                               const std::uint8_t* image = nullptr, bool interleaved_gate_up = false,
                                               SharedWeights<kSparseWorkgroupWaves>* shared_b = nullptr,
                                               unsigned split_half = 0U) {
    const auto weights = [&] {
        if constexpr (Interleaved && Pretiled) {
            return core::microscaled_pretile::WideOperand{tile.weights, image};
        } else if constexpr (Pretiled) {
            static_assert(decltype(tile.weights)::kNvfp4);
            return core::microscaled_pretile::Operand<requires { tile.pair; }>{tile.weights, image};
        } else {
            return tile.weights;
        }
    }();
    static_assert(decltype(tile.weights)::kStageColumns == kRegisterDecodeStageK);
    constexpr bool paired = requires { tile.pair; };
    constexpr bool sparse = SparseWaves != 0U;
    constexpr bool sparse_workgroup = SparseWaves == kSparseWorkgroupWaves;
    static_assert(!sparse || RowTiles == 1U);
    static_assert(!Fp16 || (Interleaved && Pretiled && SharedA && Early && !Cached));
    static_assert(kSparseDecodeRows <= 16U);
    static_assert(RowTiles * 16U <= StageRows);
    constexpr bool split = SplitM == 2U;
    static_assert(SplitM == 1U || (split && Interleaved && Pretiled && SharedA && Early && !Fp16 && !sparse &&
                                   RowTiles == 4U && StageRows == 128U));
    constexpr unsigned columns = sparse ? SparseWaves * kWaveThreads : gemm::kBN;
    const unsigned column = panel * (!Interleaved && paired ? columns / 2U : columns) +
                            wave * (!Interleaved && paired ? 16U : 32U) + (lane & 15U);
    const unsigned second = column + (!Interleaved && paired ? tile.shape.N / 2U : 16U);
    const auto& shape = tile.shape;
    // Wide descriptors may end in a partial M16 or have fewer fragments
    // than the CTA can carry. The live extent is uniform across the CTA.
    constexpr bool partial_panel = Interleaved && RowTiles > 1U;
    const unsigned live_tiles = split ? (shape.rows > first_row ? (shape.rows - first_row + 15U) / 16U : 0U)
        : partial_panel ? (shape.rows - first_row + 15U) / 16U : RowTiles;
    // A split half stages its own 64 rows at stage row first_row + 16 m + loader_row.
    const unsigned loader_row = split ? (threadIdx.x % kThreads) / kDecodeStageVectors
        : SharedA ? threadIdx.x / kDecodeStageVectors : lane & 15U;
    const unsigned loader_vector = SharedA ? threadIdx.x % kDecodeStageVectors : 0U;
    const gemm::U4* input[RowTiles]{};
#pragma unroll
    for (unsigned m = 0; m < RowTiles; ++m) {
        auto row = first_row + 16U * m + loader_row;
        if (row < shape.rows) {
            if constexpr (requires { tile.rows; }) row = tile.rows(row);
            input[m] = reinterpret_cast<const gemm::U4*>(shape.a16 + std::size_t{row} * shape.a_row) + loader_vector;
        }
    }

    constexpr bool nvfp4 = decltype(tile.weights)::kNvfp4;
    constexpr bool predecode = Interleaved ? Early && nvfp4 : (Pretiled || Early);
    constexpr bool lookahead = (Interleaved ? predecode : sparse_workgroup || predecode) && nvfp4;
    const bool upper = lane >= 16U;
    const unsigned physical_column = upper ? second : column;
    const unsigned weight_column = Interleaved && !Pretiled
        ? core::microscaled_pretile::wide_logical_column(physical_column, shape.N, paired || interleaved_gate_up)
        : physical_column;
    // A split half decodes only K16 fragments 2 split_half and 2 split_half + 1 of each K64 run: it loads only that
    // K32 vector (the same bytes; the other half loads the other vector), not the whole run twice per CTA.
    const auto load_run = [&](unsigned k) {
        if constexpr (split && requires { weights.load_tile64_half(weight_column, k, split_half); })
            return weights.load_tile64_half(weight_column, k, split_half);
        else
            return weights.load_tile64(weight_column, k);
    };
    auto ready = load_run(0U);
    ops::Acc acc0[RowTiles]{}, acc1[RowTiles]{};
    if constexpr (split) {
        // Single-buffered A and decoded-B stages (128 x 9 x 16 + 4 x 4 x 32 x 32 = 34,816 B): the first barrier
        // publishes both, the second retires their readers before the next K64 run overwrites them.
        auto& stage = stages[0];
        for (unsigned stage_k = 0U; stage_k < shape.K; stage_k += kRegisterDecodeStageK) {
            auto current = ready;
            if (stage_k + kRegisterDecodeStageK < shape.K)
                ready = load_run(stage_k + kRegisterDecodeStageK);
#pragma unroll
            for (unsigned m = 0; m < RowTiles; ++m) {
                if (m >= live_tiles) continue;
                stage[first_row + 16U * m + loader_row][loader_vector] =
                    input[m] ? input[m][stage_k / 8U] : gemm::U4{};
            }
#pragma unroll
            for (unsigned i = 0U; i < kRegisterDecodeStageK / 16U; ++i) {
                const auto fragment = current.take_fragment(i);
                if (i / 2U == split_half)
                    shared_b[0][wave][i][lane] =
                        __builtin_bit_cast(gemm::Frag, weight_fragment<Cached>(weights, fragment, cache));
            }
            __syncthreads();
#pragma unroll 1
            for (unsigned i = 0U; i < kRegisterDecodeStageK / 16U; ++i) {
                const gemm::Frag mine = shared_b[0][wave][i][lane];
                gemm::Frag peer;
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j)
                    peer[j] = STRIX_HIP_EXCHANGE16(mine[j], mine[j], false, false);
                const auto weight0 = __builtin_bit_cast(ops::Frag, upper ? peer : mine);
                const auto weight1 = __builtin_bit_cast(ops::Frag, upper ? mine : peer);
#pragma unroll
                for (unsigned m = 0; m < RowTiles; ++m) {
                    if (m >= live_tiles) continue;
                    const auto activation = __builtin_bit_cast(ops::Frag, gemm::detail::fragment(
                        reinterpret_cast<const std::uint32_t*>(&stage[first_row + 16U * m + (lane & 15U)][2U * i])));
                    acc0[m] = ops::mma<ops::Operand::bf16>(activation, weight0, acc0[m]);
                    acc1[m] = ops::mma<ops::Operand::bf16>(activation, weight1, acc1[m]);
                }
            }
            __syncthreads();
        }
    } else
    for (unsigned stage_k = 0U; stage_k < shape.K; stage_k += kRegisterDecodeStageK) {
        auto current = ready;
        if constexpr (Fp16) {
            // take_fragment advances the register window in physical order.
            // Swap its middle code packets and take their scales by logical K16.
            const auto second_codes = current.codes.second;
            current.codes.second = current.codes.third;
            current.codes.third = second_codes;
        }
        // The publish barrier also retires readers of the other half. The
        // next iteration writes that half while this one is still in use.
        const unsigned half_stage = (stage_k / kRegisterDecodeStageK) & 1U;
        if constexpr (SharedA) {
            auto& stage = stages[half_stage];
#pragma unroll
            for (unsigned m = 0; m < RowTiles; ++m) {
                if (m >= live_tiles) continue;
                auto chunk = input[m] ? input[m][stage_k / 8U] : gemm::U4{};
                if constexpr (Fp16) chunk = fp16_activation_chunk(chunk);
                stage[16U * m + loader_row][loader_vector] = chunk;
            }
            __syncthreads();
        }

        const auto step = [&](unsigned k, bool prefetch) {
            // The instruction expects both halves of a wave to carry the
            // same B. Generate one column on each half, then swap to form
            // the two replicated fragments without a duplicate decode.
            // Issue the A load before the next B tile so waiting for A at
            // the current WMMA need not drain the new B reads.
            gemm::Frag prefetched_a;
            if constexpr (lookahead && !SharedA) prefetched_a = direct_fragment(input[0], stage_k + k);
            // Start the next run before the first decode in the early
            // schedule. Its shorter live range can also help the row image.
            if constexpr (predecode) {
                if (prefetch && stage_k + kRegisterDecodeStageK < shape.K)
                    ready = weights.load_tile64(weight_column, stage_k + kRegisterDecodeStageK);
            }
            const auto fragment = current.take_fragment(k / 16U);
            const auto mine = [&] {
                if constexpr (Fp16) return fp16_weight_fragment(fragment);
                else return __builtin_bit_cast(gemm::Frag, weight_fragment<Cached>(weights, fragment, cache));
            }();
            // Issue the next packed run while the current stage still has
            // lane exchange and WMMA work to retire.
            if constexpr ((!Interleaved || Early) && !predecode) {
                if (prefetch && stage_k + kRegisterDecodeStageK < shape.K)
                    ready = weights.load_tile64(weight_column, stage_k + kRegisterDecodeStageK);
            }
            gemm::Frag peer;
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i)
                peer[i] = STRIX_HIP_EXCHANGE16(mine[i], mine[i], false, false);
            const auto weight0 = __builtin_bit_cast(ops::Frag, upper ? peer : mine);
            const auto weight1 = __builtin_bit_cast(ops::Frag, upper ? mine : peer);
#pragma unroll
            for (unsigned m = 0; m < RowTiles; ++m) {
                if (m >= live_tiles) continue;
                gemm::Frag a;
                if constexpr (lookahead && !SharedA) a = prefetched_a;
                else if constexpr (!SharedA) a = direct_fragment(input[m], stage_k + k);
                else a = gemm::detail::fragment(reinterpret_cast<const std::uint32_t*>(
                    &stages[half_stage][16U * m + (lane & 15U)][k / 8U]));
                const auto activation = __builtin_bit_cast(ops::Frag, a);
                constexpr auto operand = Fp16 ? ops::Operand::f16 : ops::Operand::bf16;
                acc0[m] = ops::mma<operand>(activation, weight0, acc0[m]);
                acc1[m] = ops::mma<operand>(activation, weight1, acc1[m]);
            }
        };
        if constexpr (Fp16) {
            step(0U, true);
#pragma unroll 1
            for (unsigned i = 1U; i < 4U; ++i) step(16U * pretile_fp16_k16(i), false);
        } else if constexpr (Interleaved && !Early) {
#pragma unroll 1
            for (unsigned k = 0U; k < kRegisterDecodeStageK; k += 16U) step(k, false);
            if (stage_k + kRegisterDecodeStageK < shape.K)
                ready = weights.load_tile64(weight_column, stage_k + kRegisterDecodeStageK);
        } else if constexpr (lookahead) {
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
            const float scale = Fp16 ? tile.weights.matrix.outer_scale : 1.0F;
            const float first_value = Fp16 ? acc0[m][i] * scale : acc0[m][i];
            const float second_value = Fp16 ? acc1[m][i] * scale : acc1[m][i];
            if constexpr (paired && Interleaved) {
                if constexpr (Fp16) {
                    tile.pair.template put_interleaved<true>(row, column, first_value);
                    tile.pair.template put_interleaved<true>(row, second, second_value);
                } else {
                    tile.pair.put_interleaved(row, column, first_value);
                    tile.pair.put_interleaved(row, second, second_value);
                }
            } else if constexpr (paired) {
                tile.pair.put(row, column, acc0[m][i], acc1[m][i]);
            } else if constexpr (Interleaved) {
                if constexpr (requires { tile.store.put_adjacent(batch, row, column, first_value); }) {
                    tile.store.put_adjacent(batch, row, column, first_value);
                    tile.store.put_adjacent(batch, row, second, second_value);
                } else {
                    const auto logical = [&](unsigned physical) {
                        return core::microscaled_pretile::wide_logical_column(physical, shape.N, interleaved_gate_up);
                    };
                    tile.store.put(batch, row, logical(column), first_value);
                    tile.store.put(batch, row, logical(second), second_value);
                }
            } else {
                tile.store.put(batch, row, column, acc0[m][i]);
                tile.store.put(batch, row, second, acc1[m][i]);
            }
        }
}

template <class Binding, unsigned SparseWaves = 0U, bool Cached = SparseWaves == 0U, bool Pretiled = false,
          bool Early = false, bool Short = false, bool SharedA = SparseWaves == 0U, unsigned PanelRows = 0U, bool Fp16 = false>
__global__ __launch_bounds__(SparseWaves != 0U ? SparseWaves * kWaveThreads
                            : PanelRows == 128U ? 2U * kThreads : kThreads,
                            Short ? 6 : PanelRows == 128U ? 1 : PanelRows != 0U ? 2 : 1)
void kernel(typename Binding::Args descriptors) {
    constexpr unsigned wide_columns = core::microscaled_pretile::kWideColumns;
    constexpr bool linear_grid = Short || PanelRows != 0U;
    const unsigned n_tiles = linear_grid ? descriptors.outputs / wide_columns : 1U;
    const unsigned batch = linear_grid ? blockIdx.x / n_tiles : blockIdx.z;
    const unsigned panel = linear_grid ? blockIdx.x % n_tiles : blockIdx.x;
    if (!Binding::active(descriptors, batch)) return;
    const auto tile = Binding::bind(descriptors, batch);
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = SparseWaves == 1U ? 0U : threadIdx.x >> 5U;
    const core::Nvfp4Bf16ScaleCache* cache = nullptr;
    if constexpr (Cached && decltype(tile.weights)::kNvfp4) {
        if constexpr (SparseWaves != 0U) {
            cache = descriptors.nvfp4_scales + descriptors.descriptor_experts[batch];
        } else if (descriptors.nvfp4_scales) {
            cache = descriptors.nvfp4_scales + descriptors.descriptor_experts[batch];
        }
    }
    const std::uint8_t* image = nullptr;
    if constexpr (Pretiled)
        image = descriptors.nvfp4_pretile + descriptors.descriptor_experts[batch] *
            (std::size_t{descriptors.inputs} / core::microscaled_pretile::kInputs *
             (descriptors.outputs / core::microscaled_pretile::kColumns) * core::microscaled_pretile::kPanelBytes);
    if constexpr (PanelRows == 128U) {
        static_assert(!Fp16);
        __shared__ DecodeStage<128U> stages[1];
        __shared__ SharedWeights<kSparseWorkgroupWaves> shared_b[1];
        const auto half = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x / kThreads)));
        project_decode<4U, 0U, false, true, true, true, true, 128U, false, 2U>(
            tile, batch, 64U * half, lane, wave % kSparseWorkgroupWaves, panel, stages, nullptr, image,
            descriptors.pair_rows != nullptr, shared_b, half);
    } else if constexpr (PanelRows != 0U) {
        __shared__ DecodeStage<PanelRows> stages[2];
        project_decode<PanelRows / 16U, 0U, false, true, true, true, true, PanelRows, Fp16>(
            tile, batch, 0U, lane, wave, panel, stages, nullptr, image, descriptors.pair_rows != nullptr);
    } else if constexpr (SparseWaves != 0U) {
        if constexpr (Short && SharedA) {
            __shared__ DecodeStage<16U> stages[2];
            project_decode<1U, SparseWaves, Cached, Pretiled, Early, Short, SharedA, 16U, Fp16>(
                tile, batch, 0U, lane, wave, panel, stages, cache, image, descriptors.pair_rows != nullptr);
        } else {
            project_decode<1U, SparseWaves, Cached, Pretiled, Early, Short, SharedA>(
                tile, batch, 0U, lane, wave, panel, nullptr, cache, image, descriptors.pair_rows != nullptr);
        }
        if constexpr (requires { Binding::template finish<SparseWaves * kWaveThreads>(descriptors); })
            Binding::template finish<SparseWaves * kWaveThreads>(descriptors);
    } else {
        __shared__ DecodeStage<kWavePanelRows> stages[2];
        for (unsigned first = 0U; first < tile.shape.rows; first += kWavePanelRows) {
            if (wave_row_tiles(tile.shape.rows, first / kWavePanelRows) == 2U)
                project_decode<2U, 0U, Cached, false, false, false, true>(tile, batch, first, lane, wave, panel, stages, cache);
            else
                project_decode<1U, 0U, Cached, false, false, false, true>(tile, batch, first, lane, wave, panel, stages, cache);
            // Both panel forms start by writing half zero. With an odd number
            // of K64 stages it is the half still being read by other waves.
            if (first + kWavePanelRows < tile.shape.rows && (tile.shape.K / kRegisterDecodeStageK) % 2U != 0U)
                __syncthreads();
        }
    }
}

// One worker handles every live panel for its expert and column slice.
template <class Binding, unsigned SparseWaves = 0U, bool Cached = SparseWaves == 0U, bool Pretiled = false,
          bool Early = false, bool Short = false, bool SharedA = SparseWaves == 0U, unsigned PanelRows = 0U, bool Fp16 = false>
inline hipError_t launch_decode(const typename Binding::Args& args, hipStream_t stream) {
    constexpr unsigned columns = SparseWaves != 0U ? SparseWaves * kWaveThreads : gemm::kBN;
    constexpr unsigned threads = SparseWaves != 0U ? SparseWaves * kWaveThreads
                                 : PanelRows == 128U ? 2U * kThreads : kThreads;
    const dim3 grid = Short || PanelRows != 0U ? dim3((args.outputs / columns) * args.count)
                                              : dim3(args.outputs / columns, 1U, args.count);
    STRIX_HIP_LAUNCH(Rdna3Layout,
        kernel<Binding, SparseWaves, Cached, Pretiled, Early, Short, SharedA, PanelRows, Fp16>
            <<<grid, threads, 0, stream>>>(args));
    return hipGetLastError();
}

template <class Binding, bool Fp16 = false>
inline hipError_t launch_wide_pretile(const typename Binding::Args& args, hipStream_t stream) {
    const unsigned panels = args.outputs / core::microscaled_pretile::kWideColumns;
    if (panels == 0U || args.count > std::numeric_limits<unsigned>::max() / panels)
        return hipErrorInvalidValue;
    if (args.max_tile_rows <= 16U)
        return launch_decode<Binding, 0U, false, true, true, false, true, 16U, Fp16>(args, stream);
    if (args.schedule == Schedule::pretile_m32)
        return launch_decode<Binding, 0U, false, true, true, false, true, 32U, Fp16>(args, stream);
    if (args.schedule == Schedule::pretile_m128) {
        if constexpr (Fp16) return hipErrorInvalidValue;
        else return launch_decode<Binding, 0U, false, true, true, false, true, 128U>(args, stream);
    }
    return launch_decode<Binding, 0U, false, true, true, false, true, 64U, Fp16>(args, stream);
}

template <class Binding>
inline hipError_t launch_short(const typename Binding::Args& args, hipStream_t stream) {
    constexpr bool nvfp4 = decltype(std::declval<typename Binding::Tile>().weights)::kNvfp4;
    constexpr unsigned waves = kSparseWorkgroupWaves;
    const unsigned panels = args.outputs / core::microscaled_pretile::kWideColumns;
    if (panels == 0U || args.count > std::numeric_limits<unsigned>::max() / panels)
        return hipErrorInvalidValue;
    if constexpr (nvfp4)
        if (args.arithmetic == Arithmetic::pretile_fp16)
            return launch_decode<Binding, waves, false, true, true, true, true, 0U, true>(args, stream);
    if constexpr (nvfp4)
        if (args.nvfp4_pretile) return launch_decode<Binding, waves, false, true, true, true, true>(args, stream);
    return launch_decode<Binding, waves, false, false, true, true, true>(args, stream);
}

template <class Binding, unsigned Waves>
inline hipError_t launch_sparse(const typename Binding::Args& args, hipStream_t stream) {
    if constexpr (decltype(std::declval<typename Binding::Tile>().weights)::kNvfp4) {
        if (args.nvfp4_pretile) {
            if (args.nvfp4_scales) return launch_decode<Binding, Waves, true, true>(args, stream);
            return launch_decode<Binding, Waves, false, true>(args, stream);
        }
        if (sparse_early_lookahead()) {
            if (args.nvfp4_scales) return launch_decode<Binding, Waves, true, false, true>(args, stream);
            return launch_decode<Binding, Waves, false, false, true>(args, stream);
        }
        if (args.nvfp4_scales) return launch_decode<Binding, Waves, true>(args, stream);
    }
    return launch_decode<Binding, Waves>(args, stream);
}

}  // namespace strix::moe_core::grouped_microscaled::register_wmma

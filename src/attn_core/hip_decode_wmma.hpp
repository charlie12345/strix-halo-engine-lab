#pragma once

#include "hip_decode_wmma_plan.hpp"
#include "prepared_bf16_packed_decode.hpp"
#include "strix/hip/legacy_launch.hpp"

#include <cstdio>

namespace strix::attn_core::dense::packed_decode {

inline attn::HipDecodeWmma resolve_hip_decode_wmma(profile::Name tier) {
    const bool trial = envcfg::flag(attn::kHipDecodeWmmaLever.env.data(), false, EnvFlagMatch::exact);
    if (!trial || (tier != profile::Name::fast && tier != profile::Name::turbo)) return {};
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) return {};
    const std::string_view target = properties.gcnArchName;
    return attn::HipDecodeWmma::resolve(tier, target.substr(0U, target.find(':')), trial);
}

template <class Policy>
inline constexpr kv::Form wmma_kv_form = [] {
    if constexpr (DensePagedPieces<Policy>) return Policy::kv_form;
    else return kv::Form::bf16;
}();

template <class Policy>
inline constexpr bool wmma_supported = [] {
    if constexpr (!requires { Policy::kHipDecodeWmma; }) return false;
    else if constexpr (!Policy::kHipDecodeWmma || !supported<Policy> || Policy::Shape::dim != 128U) return false;
    else if constexpr (wmma_kv_form<Policy> == kv::Form::int8_token) return Policy::kPairedPagedKv;
    else return wmma_kv_form<Policy> == kv::Form::bf16;
}();

template <class Page>
__device__ __forceinline__ const std::uint8_t* wmma_page_row(const Page& page, unsigned key, bool value) {
    if (key < page.begin || key >= page.end) return nullptr;
    return page.block ? page.template row_pointer<true>(key, value) : page.template row_pointer<false>(key, value);
}

enum class WmmaPanels { one, two, per_window };

template <kv::Form Form, WmmaPanels Mode>
inline void note_hip_decode_wmma() {
    constexpr auto panels = Mode == WmmaPanels::one ? "bq16" :
        Mode == WmmaPanels::two ? "bq32" : "window-bq16-or-bq32";
    static const int receipt = std::fprintf(stderr,
        "strix-hip-decode-wmma/v3 identity=%s kv=%s panel_policy=%s event=enqueue\n",
        attn::HipDecodeWmma::identity, Form == kv::Form::int8_token ? "int8" : "bf16", panels);
    static_cast<void>(receipt);
}

template <class Lanes>
inline constexpr bool wmma_contiguous_window = [] {
    if constexpr (requires { Lanes::kWmmaContiguousWindow; }) return Lanes::kWmmaContiguousWindow;
    else return false;
}();

// One workgroup owns a KV head, a query window (or segment), and a
// Split-KV record. For BQ32 both waves reuse the same K/V tile. For BQ16
// each wave processes alternating 16-key tiles of the same split.
template <WmmaPanels Mode, class Policy, class BaseArgs, class Lanes>
__global__ __launch_bounds__(2U * wave_width) void flash_wmma(
    BaseArgs base, Lanes lanes, unsigned count, float* workspace, std::size_t lane_ws,
    bool singletons, bool filter_short) {
    using S = typename Policy::Shape;
    using Tile = HipDecodeWmmaTile<S::group>;
    constexpr unsigned D = S::dim, G = S::group, F = S::frags;
    constexpr unsigned pieces = D / 8U, query_pitch = D + 8U;
    constexpr unsigned query_columns = Mode == WmmaPanels::one ? columns : 2U * columns;
    constexpr unsigned key_tiles = Mode == WmmaPanels::two ? 1U : 2U;
    constexpr auto operand = tile::Operand::bf16;
    constexpr bool int8 = wmma_kv_form<Policy> == kv::Form::int8_token;
    constexpr bool direct_key_storage = int8 && Mode == WmmaPanels::one;
    static_assert(wmma_supported<Policy> && columns == attn::HipDecodeWmma::panel_queries);
    const unsigned kv_head = blockIdx.y, split = blockIdx.z;
    constexpr bool contiguous = wmma_contiguous_window<Lanes>;
    const unsigned first = contiguous ? blockIdx.x * Tile::tile_rows : blockIdx.x;
    const unsigned rows = [&] {
        if constexpr (contiguous) {
            const unsigned remaining = count - first;
            return remaining < Tile::tile_rows ? remaining : Tile::tile_rows;
        } else {
            if (singletons) return 1U;
            return Tile::count(first, count, [&](unsigned i) { return lanes.continues_window(i); });
        }
    }();
    if (rows == 0U || skip_unreadable_prepared_lane<Policy>(base, lanes, first)) return;

    auto args = prepared_lane_args<Policy>(base, lanes, first);
    args.rows = rows;
    if (filter_short && rows == 1U && hip_decode_wmma_short(args.first_position, args.window)) {
        // A singleton tile can also be the tail of a multi-tile verify window.
        // Its fallback launch sees the whole window and will skip that row.
        const bool verify_tail = !singletons && first != 0U && lanes.continues_window(first);
        if (!verify_tail) return;
    }
    if (!Policy::valid(args)) {
        if (threadIdx.x == 0U && split == 0U) atomicOr(base.failure, 2U);
        return;
    }
    const unsigned begin = args.first_position, window = args.window;
    unsigned first_tile = UINT_MAX, last_tile = 0U;
    bool owns_split = false;
    for (unsigned r = 0U; r < rows; ++r) {
        const auto partition = decode_key_partition(begin + r, window);
        if (split >= partition.splits) continue;
        owns_split = true;
        const auto range = split_tiles(partition, split);
        if (range.begin == range.end) continue;
        first_tile = min(first_tile, range.begin);
        last_tile = max(last_tile, range.end);
    }
    if (!owns_split) return;

    const unsigned wave = threadIdx.x / wave_width;
    const unsigned lane = threadIdx.x % wave_width, column = lane % columns, half = lane / columns;
    const bool two_panels = Mode == WmmaPanels::two || (Mode == WmmaPanels::per_window && Tile::uses_two_panels(rows));
    const bool direct_keys = int8 && !two_panels;
    const unsigned query_index = (two_panels ? wave * columns : 0U) + column;
    const unsigned key_wave = two_panels ? 0U : wave;
    const unsigned row = query_index / G, head = kv_head * G + query_index % G;
    const unsigned position = begin + min(row, rows - 1U);
    const auto partition = decode_key_partition(position, window);
    const auto range = split_tiles(partition, split);
    const bool write = row < rows && split < partition.splits;
    const unsigned lo = mask::window_lo(position, window);

    struct KvTile {
        tile::U4 k[direct_key_storage ? 1U : columns * pieces];
        alignas(16) std::uint16_t v[D * columns];
        float key_scale[int8 ? columns : 1U], value_scale[int8 ? columns : 1U];
    };
    union KeyScratch {
        KvTile kv[key_tiles];
        tile::Acc numerator[F][wave_width];
    };
    __shared__ KeyScratch scratch;
    __shared__ float key_max[columns], key_sum[columns];
    alignas(16) __shared__ std::uint16_t q[query_columns * query_pitch];
    auto* const query = q + query_index * query_pitch;
    // In key-parallel mode just wave 0 publishes the shared queries.
    if (two_panels || wave == 0U) {
        bool bad_query = false;
        const auto* src = write ? reinterpret_cast<const float4*>(Policy::query(args, row, head)) : nullptr;
#pragma unroll
        for (unsigned f = 0U; f < F; ++f) {
            const unsigned d = f * 16U + half * 8U;
            const auto packet = src ? tile::pack8<operand>(src[d / 4U], src[d / 4U + 1U]) : tile::U4{};
            *reinterpret_cast<tile::U4*>(query + d) = packet;
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i)
                bad_query |= (packet[i] & 0x7f800000U) == 0x7f800000U || (packet[i] & 0x7f80U) == 0x7f80U;
        }
        if (bad_query) atomicOr(base.failure, 4U);
    }

    constexpr float neg_inf = -__builtin_huge_valf();
    float maximum = neg_inf, denominator = 0.0F;
    tile::Acc numerator[F];
#pragma unroll
    for (unsigned f = 0U; f < F; ++f) numerator[f] = tile::acc_zero();

    auto& kv_tile = scratch.kv[key_wave];
    const unsigned key_stride = two_panels ? 1U : 2U;
    const unsigned worker = two_panels ? threadIdx.x : lane;
    const unsigned workers = two_panels ? 2U * wave_width : wave_width;
    for (unsigned step = first_tile; step < last_tile; step += key_stride) {
        const unsigned t = step + key_wave;
        const unsigned key_begin = t * columns;
        // Adjacent lanes read adjacent 8-component packets. Resolve each
        // page exactly as for prepared flash, including wraps.
        const auto stage = [&](const auto& load) {
#pragma unroll 1
            for (unsigned i = worker; i < columns * pieces; i += workers) {
                const unsigned key = i / pieces, piece = i % pieces;
                const auto [key_piece, value_piece] = load(key, piece);
                if constexpr (!direct_key_storage) {
                    if (!direct_keys) kv_tile.k[tile::piece_slot(key, piece, pieces)] = key_piece;
                }
                stage_value_piece(kv_tile.v, key, piece, value_piece);
            }
        };
        if (t < last_tile) {
            struct PacketPair { tile::U4 k, v; };
            if constexpr (DensePagedPieces<Policy>) {
                const auto page = Policy::read_kv_tile_pieces(args, key_begin, kv_head);
                stage([&](unsigned key, unsigned piece) -> PacketPair {
                    const auto* k_row = wmma_page_row(page, key, false);
                    const auto* v_row = wmma_page_row(page, key, true);
                    if constexpr (int8) {
                        const auto key_head = HipPagedInt8Head::bind(page.layout, k_row, kv_head);
                        const auto value_head = HipPagedInt8Head::bind(page.layout, v_row, kv_head);
                        if (piece == 0U) {
                            kv_tile.key_scale[key] = key_head.scale;
                            kv_tile.value_scale[key] = value_head.scale;
                        }
                        const auto v = value_head.template load_unscaled<tile::U4>(piece * 8U);
                        if (direct_keys) return {{}, v};
                        return {key_head.template load_unscaled<tile::U4>(piece * 8U), v};
                    } else {
                        const auto load = [&](const std::uint8_t* src) -> tile::U4 {
                            return src ? reinterpret_cast<const tile::U4*>(page.layout.codes(src, kv_head))[piece]
                                       : tile::U4{};
                        };
                        return {load(k_row), load(v_row)};
                    }
                });
            } else {
                stage([&](unsigned key, unsigned piece) -> PacketPair {
                    const auto v = reinterpret_cast<const tile::U4*>(Policy::value(args, key_begin + key, kv_head))[piece];
                    return {reinterpret_cast<const tile::U4*>(Policy::key(args, key_begin + key, kv_head))[piece], v};
                });
            }
        }
        __syncthreads();

        // A key wave can be idle on the last iteration of an odd split.
        // Every lane in an active wave participates in WMMA and the shuffles.
        if (t < last_tile) {
            auto logits = [&] {
                const auto direct_score = [&]<class P>() {
                    // BQ16 uses the same direct fragment order in both
                    // dedicated and mixed-window launches.
                    const auto page = P::read_kv_tile_pieces(args, key_begin, kv_head);
                    const auto key = HipPagedInt8Head::bind(page.layout, wmma_page_row(page, column, false), kv_head);
                    return score<F, true>(query, [&](unsigned d, bool) {
                        return key.template load_unscaled<tile::U4>(d);
                    }, lane);
                };
                if constexpr (direct_key_storage) {
                    return direct_score.template operator()<Policy>();
                } else {
                    if constexpr (int8 && Mode == WmmaPanels::per_window) {
                        if (direct_keys) return direct_score.template operator()<Policy>();
                    }
                    tile::Acc even_score = tile::acc_zero(), odd_score = tile::acc_zero();
#pragma unroll 1
                    for (unsigned f = 0U; f < F; f += 2U) {
                        even_score = tile::mma<operand>(tile::frag_swz(kv_tile.k, column, f, pieces),
                            tile::frag32(query + f * 16U), even_score);
                        odd_score = tile::mma<operand>(tile::frag_swz(kv_tile.k, column, f + 1U, pieces),
                            tile::frag32(query + (f + 1U) * 16U), odd_score);
                    }
                    return even_score + odd_score;
                }
            }();

            const bool active = write && t >= range.begin && t < range.end;
            const bool whole = active && key_begin >= lo && key_begin + columns - 1U <= position;
            const unsigned last_key = key_begin + columns - 1U;
            const bool bias_tile = args.relative_bias.extent != 0U &&
                (last_key >= position || position - last_key < args.relative_bias.extent);
            float next_max = maximum;
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                const unsigned offset = tile::acc_row(e, lane), key = key_begin + offset;
                const bool visible = whole || (active && key >= lo && key <= position);
                if (visible) {
                    float scale = Policy::kScaleLog2;
                    if constexpr (int8) scale *= kv_tile.key_scale[offset];
                    logits[e] *= scale;
                    if constexpr (DenseScoreBias<Policy>) {
                        if (bias_tile) logits[e] += Policy::score_bias(args, row, head, position, key) * 1.4426950408889634F;
                    }
                } else {
                    logits[e] = neg_inf;
                }
                next_max = max(next_max, logits[e]);
            }
            next_max = max(next_max, __shfl_xor(next_max, 16, 32));
            const float alpha = active ? __builtin_amdgcn_exp2f(maximum - next_max) : 1.0F;
            float sum = 0.0F;
            std::uint32_t pair[4];
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                float a = active ? __builtin_amdgcn_exp2f(logits[2U * i] - next_max) : 0.0F;
                float b = active ? __builtin_amdgcn_exp2f(logits[2U * i + 1U] - next_max) : 0.0F;
                sum += a + b;
                if constexpr (int8) {
                    a *= kv_tile.value_scale[4U * i + half];
                    b *= kv_tile.value_scale[4U * i + half + 2U];
                }
                pair[i] = tile::pack2<operand>(a, b);
            }
            denominator = denominator * alpha + (sum + __shfl_xor(sum, 16, 32));
            maximum = next_max;
            tile::Frag p;
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                const auto other = __shfl_xor(pair[i], 16, 32);
                const auto even = half == 0U ? pair[i] : other;
                const auto odd = half == 0U ? other : pair[i];
                p[4U * i] = static_cast<std::uint16_t>(even);
                p[4U * i + 1U] = static_cast<std::uint16_t>(odd);
                p[4U * i + 2U] = static_cast<std::uint16_t>(even >> 16U);
                p[4U * i + 3U] = static_cast<std::uint16_t>(odd >> 16U);
            }
#pragma unroll
            for (unsigned f = 0U; f < F; ++f) {
                numerator[f] = tile::mma<operand>(tile::frag_slot32(kv_tile.v, f * 16U + column), p, numerator[f] * alpha);
                // Keep one V fragment live while advancing the accumulator file.
                asm volatile("" : "+v"(numerator[f]));
            }
        }
        __syncthreads();
    }

    if (!two_panels) {
        if (wave != 0U) {
            if (half == 0U) {
                key_max[column] = maximum;
                key_sum[column] = denominator;
            }
#pragma unroll
            for (unsigned f = 0U; f < F; ++f) scratch.numerator[f][lane] = numerator[f];
        }
        __syncthreads();
        if (wave != 0U) return;
        // Merge in FP32 before publishing the established Split-KV record.
        // An empty key wave contributes no statistics or values.
        const float other_sum = key_sum[column];
        if (other_sum != 0.0F) {
            const float other_max = key_max[column];
            const float merged_max = max(maximum, other_max);
            const float own_weight = denominator != 0.0F ? __builtin_amdgcn_exp2f(maximum - merged_max) : 0.0F;
            const float other_weight = __builtin_amdgcn_exp2f(other_max - merged_max);
            denominator = denominator * own_weight + other_sum * other_weight;
            maximum = merged_max;
#pragma unroll
            for (unsigned f = 0U; f < F; ++f)
                numerator[f] = numerator[f] * own_weight + scratch.numerator[f][lane] * other_weight;
        }
    }

    if (!write) return;
    SinkRebase sink;
    float* output = nullptr;
    const bool partial = partition.splits > 1U;
    if (partial) {
        const unsigned heads = args.kv_heads * G;
        auto* partials = workspace + std::size_t(first + row) * lane_ws;
        const auto record = std::size_t(split) * heads + head;
        output = partials + record * D;
        if (half == 0U) {
            auto* stats = partials + std::size_t(partition.splits) * heads * D + record * 2U;
            stats[0] = maximum;
            stats[1] = denominator;
        }
    } else {
        output = Policy::out(args, row, head);
        if constexpr (DenseRebasedSink<Policy>) {
            sink.add(Policy::sink(args, row, head) * 1.4426950408889634F - maximum, denominator);
        } else if constexpr (DenseSink<Policy>) {
            denominator += __builtin_amdgcn_exp2f(Policy::sink(args, row, head) * 1.4426950408889634F - maximum);
        }
    }

    bool bad_value = false;
#pragma unroll
    for (unsigned f = 0U; f < F; ++f) {
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) {
            float value = numerator[f][e];
            if (!partial) {
                value = sink.divide(value, denominator);
                bad_value |= (__builtin_bit_cast(unsigned, value) & 0x7f800000U) == 0x7f800000U;
            }
            output[f * columns + tile::acc_row(e, lane)] = value;
        }
    }
    if (bad_value) atomicOr(base.failure, 1U);
}

template <class Policy, class BaseArgs, class Lanes>
hipError_t launch_wmma(BaseArgs base, Lanes lanes, unsigned count, unsigned splits, hipStream_t stream,
                       float* workspace, std::size_t lane_ws, attn::HipDecodeWmma wmma,
                       bool filter_short = false) {
    if (count == 0U) return hipSuccess;
    using Tile = HipDecodeWmmaTile<Policy::Shape::group>;
    const unsigned grid_rows = wmma_contiguous_window<Lanes> ? 1U + (count - 1U) / Tile::tile_rows : count;
    const dim3 grid(grid_rows, base.kv_heads, splits);
    const unsigned max_rows = wmma_contiguous_window<Lanes> || wmma.max_window_rows == 0U
        ? count : wmma.max_window_rows;
    const auto launch = [&]<WmmaPanels Mode> {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_wmma<Mode, Policy, BaseArgs, Lanes>),
                            grid, dim3(2U * wave_width), 0, stream, base, lanes, count, workspace, lane_ws,
                            max_rows == 1U, filter_short);
        const auto status = hipGetLastError();
        if (status == hipSuccess) note_hip_decode_wmma<wmma_kv_form<Policy>, Mode>();
        return status;
    };
    if (!Tile::uses_two_panels(max_rows)) return launch.template operator()<WmmaPanels::one>();
    if constexpr (wmma_contiguous_window<Lanes>) {
        const unsigned tail = 1U + (count - 1U) % Tile::tile_rows;
        if (Tile::uses_two_panels(tail)) return launch.template operator()<WmmaPanels::two>();
    }
    return launch.template operator()<WmmaPanels::per_window>();
}

} // namespace strix::attn_core::dense::packed_decode

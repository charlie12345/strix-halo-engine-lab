#pragma once
// BF16 QSA scorer. Included after the QSA views and K16 score contract.
// Keys are shared between the query heads. Sum K16 panels in order, then ReLU
// each head before the ascending FP32 head sum. Native C feedback is a different identity.
namespace qsa_flash {
#if STRIX_HAS_WMMA_BF16_W32
template <bool Packed>
__device__ __forceinline__ void load_score_wmma_keys(std::uint16_t (&keys)[64][136],
    const void* pooled_keys, unsigned base, unsigned scored_blocks, unsigned tid) {
    if constexpr (Packed) {
        // The 128-component pool rows and 136-component LDS rows have 16-byte aligned spans.
        // Move eight BF16 words per lane load/store, including zeros for the last strip's tail.
        constexpr unsigned span = sizeof(uint4) / sizeof(std::uint16_t);
        static_assert(kDim % span == 0U && 136U % span == 0U);
        const auto* source = static_cast<const std::uint16_t*>(pooled_keys);
        for (unsigned z = tid * span; z < 64U * kDim; z += 128U * span) {
            const unsigned b = base + z / kDim, f = z % kDim;
            uint4 values{};
            if (b < scored_blocks)
                values = *reinterpret_cast<const uint4*>(source + static_cast<std::uint64_t>(b) * kDim + f);
            *reinterpret_cast<uint4*>(&keys[z / kDim][f]) = values;
        }
    } else {
        for (unsigned z = tid; z < 64U * kDim; z += 128U) {
            const unsigned b = base + z / kDim, f = z % kDim;
            std::uint16_t value = 0U;
            if (b < scored_blocks) {
                const auto at = static_cast<std::uint64_t>(b) * kDim + f;
                value = static_cast<std::uint16_t>(__float_as_uint(static_cast<const float*>(pooled_keys)[at]) >> 16U);
            }
            keys[z / kDim][f] = value;
        }
    }
}

// KUnroll bounds the live K16 fragments (the tall kernel's loop state needs the headroom);
// the K16 panels are summed in the same ascending order for every KUnroll.
template <unsigned Rows, unsigned KUnroll = kDim / 16U>
__device__ __forceinline__ void score_wmma_panel(const QsaRowsScoreViews<Rows>& views,
    const std::uint16_t (&keys)[64][136], std::uint16_t (&query)[16][136],
    unsigned base, unsigned r0, float* maxima, unsigned maxima_stride, unsigned tid) {
    using bf16x16 = unsigned short __attribute__((ext_vector_type(16)));
    using f32x8 = float __attribute__((ext_vector_type(8)));
    const unsigned lane = tid % 32U, wave = tid / 32U;
    const auto fragment = [](const std::uint16_t* p) {
        bf16x16 v;
        const uint4 lo = reinterpret_cast<const uint4*>(p)[0], hi = reinterpret_cast<const uint4*>(p)[1];
        __builtin_memcpy(&v, &lo, 16U);
        __builtin_memcpy(reinterpret_cast<char*>(&v) + 16U, &hi, 16U);
        return v;
    };
    f32x8 total{};
#pragma unroll
    for (unsigned h = 0U; h < kHeads; ++h) {
        for (unsigned z = tid; z < 16U * kDim; z += 128U) {
            const unsigned r = r0 + z / kDim, f = z % kDim;
            // Dense-prefix rows may have no query projection; do not read it.
            query[z / kDim][f] = views.blocks[r] ? static_cast<std::uint16_t>(
                __float_as_uint(views.index_query[r][h * kDim + f]) >> 16U) : 0U;
        }
        __syncthreads();
        f32x8 dot{};
#pragma unroll KUnroll
        for (unsigned k = 0U; k < kDim; k += 16U) {
            const auto a = fragment(&query[lane % 16U][k]);
            const auto b = fragment(&keys[wave * 16U + lane % 16U][k]);
            const f32x8 panel = STRIX_HIP_WMMA_BF16(a, b, f32x8{});
            dot += panel;
        }
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) total[e] += fmaxf(dot[e], 0.0F);
        __syncthreads(); // every wave has finished reading this head's query
    }
    const unsigned b = base + wave * 16U + lane % 16U;
#pragma unroll
    for (unsigned e = 0U; e < 8U; ++e) {
        const unsigned r = r0 + 2U * e + lane / 16U;
        const float score = total[e] / sqrtf(static_cast<float>(kDim));
        if (b < views.blocks[r]) views.block_scores[r][b] = score;
        if (maxima) {
            float m = b < views.blocks[r] ? score : -INFINITY;
            m = fmaxf(m, __shfl_xor(m, 1, 32));
            m = fmaxf(m, __shfl_xor(m, 2, 32));
            if ((lane & 3U) == 0U && b < views.blocks[r])
                maxima[static_cast<std::uint64_t>(r) * maxima_stride + b / kGroup] = m;
        }
    }
}
#endif

// One CTA per QsaPanelScoreTile: a 16-row query panel of one descriptor (grid.x, panel
// fastest so the CTAs sharing a key chunk run together) by `strips` 64-block key strips
// (grid.y). The panel's BF16 query for every head is staged once; each wave of four reads
// its 16 keys' B fragments from the pool into registers. Tiles, the K16 panel order, the
// per-head ReLU and the ascending head sum are those of score_wmma_panel (same bits).
namespace threshold_plan = ::strix::attn_core::qsa_threshold;

enum class PanelScoreOutput { dense, sample, candidates, fallback };

struct ThresholdScoreState {
    unsigned prefix, count;
};

template <unsigned Rows, bool Batch, bool Packed, PanelScoreOutput Output>
__device__ __forceinline__ void index_score_wmma_panel(
    QsaRowsScoreViews<Rows> single, const void* pooled_keys, std::uint32_t scored_blocks,
    float* maxima, std::uint32_t maxima_stride, const ScoreGroup<Rows>* groups, std::uint32_t strips,
    ThresholdScoreState* states, unsigned topk) {
#if STRIX_HAS_WMMA_BF16_W32
    using Tile = QsaPanelScoreTile;
    static_assert(Tile::panel_rows == 16U && Tile::strip_blocks == 64U && Rows % Tile::panel_rows == 0U);
    constexpr unsigned panels = Rows / Tile::panel_rows;
    const unsigned group = blockIdx.x / panels, r0 = blockIdx.x % panels * Tile::panel_rows;
    const auto& views = [&]() -> const QsaRowsScoreViews<Rows>& {
        if constexpr (Batch) return groups[group].views;
        else return single;
    }();
    if constexpr (Batch) {
        const auto& g = groups[group];
        scored_blocks = g.blocks; maxima = g.maxima; maxima_stride = g.maxima_stride;
    }
    unsigned extent = scored_blocks;
    if constexpr (Output == PanelScoreOutput::sample) extent = threshold_plan::sample_count(scored_blocks);
    if constexpr (Output == PanelScoreOutput::candidates) {
        const unsigned sampled = threshold_plan::sample_count(scored_blocks);
        extent = (threshold_plan::strips(scored_blocks) - threshold_plan::strips(sampled)) * Tile::strip_blocks;
    }
    const unsigned first = blockIdx.y * strips * Tile::strip_blocks;
    if (first >= extent) return; // uniform, before the barrier
    const unsigned tid = threadIdx.x, lane = tid % 32U, wave = tid / 32U;
    if constexpr (Output == PanelScoreOutput::candidates || Output == PanelScoreOutput::fallback) states += group * Rows;
    [[maybe_unused]] unsigned failed = 0U;
    if constexpr (Output == PanelScoreOutput::fallback) {
        const bool retry = lane < Tile::panel_rows && !threshold_plan::accepted(states[r0 + lane].count, topk);
        failed = static_cast<unsigned>(__ballot(retry));
        if (!failed) return; // all waves see the same 16 rows
    }
    using bf16x16 = unsigned short __attribute__((ext_vector_type(16)));
    using f32x8 = float __attribute__((ext_vector_type(8)));
    __shared__ __align__(32) std::uint16_t query[kHeads][16][136];
    [[maybe_unused]] __shared__ unsigned cutoff[Tile::panel_rows];
    if constexpr (Output == PanelScoreOutput::candidates) {
        if (tid < Tile::panel_rows) cutoff[tid] = states[r0 + tid].prefix;
    }
    // Threshold outputs: the panel's row descriptors (visible blocks, score row) are read once per CTA into LDS
    // instead of two dependent global loads per output row in every strip epilogue. Same values, same bits.
    // Measured on gfx1151 (no model, P=65792 / 245760): threshold path -4 % / -1 %; the dense output measured
    // +4 % / +0.6 % slower with it and keeps its global reads (unchanged machine code).
    constexpr bool staged_rows = Output != PanelScoreOutput::dense;
    [[maybe_unused]] __shared__ std::uint32_t row_blocks[Tile::panel_rows];
    [[maybe_unused]] __shared__ float* row_scores[Tile::panel_rows];
    if constexpr (staged_rows) {
        if (tid < Tile::panel_rows) {
            row_blocks[tid] = views.blocks[r0 + tid];
            row_scores[tid] = views.block_scores[r0 + tid];
        }
    }
    // Eight FP32 values -> eight truncated BF16 values, in order (x holds values 0-3, y 4-7).
    const auto pack = [](uint4 x, uint4 y) {
        return uint4{(x.x >> 16U) | (x.y & 0xffff0000U), (x.z >> 16U) | (x.w & 0xffff0000U),
            (y.x >> 16U) | (y.y & 0xffff0000U), (y.z >> 16U) | (y.w & 0xffff0000U)};
    };
    // Two lanes per (head, row) half-row segment: one pointer hop, then independent 16-byte loads.
    constexpr unsigned half = kDim / 2U, words = half / 8U;
    static_assert(kDim % 16U == 0U && 136U % 8U == 0U);
    for (unsigned seg = tid; seg < kHeads * 16U * 2U; seg += 128U) {
        const unsigned h = seg / 32U, r = seg / 2U % 16U, part = seg % 2U;
        uint4 w[words]{};
        // Dense-prefix rows may have no query projection; do not read it.
        if (views.blocks[r0 + r]) {
            const float* src = views.index_query[r0 + r] + h * kDim + part * half;
            if ((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U) {
                const auto* p = reinterpret_cast<const uint4*>(src);
#pragma unroll
                for (unsigned j = 0U; j < words; ++j) w[j] = pack(p[2U * j], p[2U * j + 1U]);
            } else {
#pragma unroll
                for (unsigned j = 0U; j < words; ++j) {
                    const float* s = src + 8U * j;
                    w[j] = pack(uint4{__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3])},
                        uint4{__float_as_uint(s[4]), __float_as_uint(s[5]), __float_as_uint(s[6]), __float_as_uint(s[7])});
                }
            }
        }
        auto* dst = reinterpret_cast<uint4*>(&query[h][r][part * half]);
#pragma unroll
        for (unsigned j = 0U; j < words; ++j) dst[j] = w[j];
    }
    __syncthreads(); // the only barrier: the staged panel is read-only below
    const auto fragment = [](const std::uint16_t* p) {
        bf16x16 v;
        const uint4 lo = reinterpret_cast<const uint4*>(p)[0], hi = reinterpret_cast<const uint4*>(p)[1];
        __builtin_memcpy(&v, &lo, 16U);
        __builtin_memcpy(reinterpret_cast<char*>(&v) + 16U, &hi, 16U);
        return v;
    };
    const unsigned end = first + min(strips * Tile::strip_blocks, extent - first);
    for (unsigned logical = first; logical < end; logical += Tile::strip_blocks) {
        unsigned base = logical;
        if constexpr (Output == PanelScoreOutput::sample) base = threshold_plan::sample_block(logical);
        if constexpr (Output == PanelScoreOutput::candidates) base = threshold_plan::bulk_block(logical / Tile::strip_blocks);
        // Keep the panel's A fragments in LDS: hoisting all heads x K16 of them out of the strip
        // loop would need 256 VGPRs on top of the B fragments and spill.
        asm volatile("" ::: "memory");
        const unsigned b = base + wave * 16U + lane % 16U;
        // B fragments as load_score_wmma_keys stages them: truncated BF16, zeros past the scored blocks.
        bf16x16 key[kDim / 16U];
#pragma unroll
        for (unsigned k = 0U; k < kDim / 16U; ++k) {
            uint4 lo{}, hi{};
            if (b < scored_blocks) {
                if constexpr (Packed) {
                    const auto* p = reinterpret_cast<const uint4*>(static_cast<const std::uint16_t*>(pooled_keys) +
                        static_cast<std::uint64_t>(b) * kDim + k * 16U);
                    lo = p[0]; hi = p[1];
                } else {
                    const auto* p = reinterpret_cast<const uint4*>(static_cast<const float*>(pooled_keys) +
                        static_cast<std::uint64_t>(b) * kDim + k * 16U);
                    lo = pack(p[0], p[1]); hi = pack(p[2], p[3]);
                }
            }
            __builtin_memcpy(&key[k], &lo, 16U);
            __builtin_memcpy(reinterpret_cast<char*>(&key[k]) + 16U, &hi, 16U);
        }
        f32x8 total{};
#pragma unroll 1 // one head's eight A fragments live at a time
        for (unsigned h = 0U; h < kHeads; ++h) {
            f32x8 dot{};
#pragma unroll
            for (unsigned k = 0U; k < kDim / 16U; ++k) {
                const auto a = fragment(&query[h][lane % 16U][k * 16U]);
                const f32x8 panel = STRIX_HIP_WMMA_BF16(a, key[k], f32x8{});
                dot += panel;
            }
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) total[e] += fmaxf(dot[e], 0.0F);
        }
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) {
            const unsigned i = 2U * e + lane / 16U, r = r0 + i;
            const float score = total[e] / sqrtf(static_cast<float>(kDim));
            const bool visible = staged_rows && b < row_blocks[i];
            float* const row = staged_rows ? row_scores[i] : nullptr;
            if constexpr (Output == PanelScoreOutput::sample) {
                if (visible) row[2U * threshold_plan::capacity + logical + b - base] = score;
            } else if constexpr (Output == PanelScoreOutput::candidates) {
                auto& state = states[r];
                const bool keep = visible && threshold_plan::keep(score, radix3::order_key(score), cutoff[i]);
                const unsigned lane_half = lane & 16U;
                const unsigned votes = static_cast<unsigned>(__ballot(keep)) & (0xffffU << lane_half);
                if (votes) {
                    const unsigned leader = static_cast<unsigned>(__ffs(static_cast<int>(votes))) - 1U;
                    unsigned start = 0U;
                    if (lane == leader) start = atomicAdd(&state.count, static_cast<unsigned>(__popc(votes)));
                    start = __shfl(start, static_cast<int>(leader), 32);
                    const unsigned slot = start + static_cast<unsigned>(__popc(votes & ((1U << lane) - 1U)));
                    if (keep && slot < threshold_plan::capacity) {
                        row[slot] = score;
                        row[threshold_plan::capacity + slot] = static_cast<float>(b);
                    }
                }
            } else if constexpr (Output == PanelScoreOutput::fallback) {
                if ((failed & (1U << i)) && visible) row[b] = score;
            } else {
                if (b < views.blocks[r]) views.block_scores[r][b] = score;
                if (maxima) {
                    float m = b < views.blocks[r] ? score : -INFINITY;
                    m = fmaxf(m, __shfl_xor(m, 1, 32));
                    m = fmaxf(m, __shfl_xor(m, 2, 32));
                    if ((lane & 3U) == 0U && b < views.blocks[r])
                        maxima[static_cast<std::uint64_t>(r) * maxima_stride + b / kGroup] = m;
                }
            }
        }
    }
#else
    (void)single; (void)pooled_keys; (void)scored_blocks; (void)maxima; (void)maxima_stride; (void)groups; (void)strips;
    (void)states; (void)topk;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}
template <unsigned Rows, bool Batch, bool Packed>
__global__ __launch_bounds__(128) void index_score_wmma_kernel(
    QsaRowsScoreViews<Rows> single, const void* pooled_keys, std::uint32_t scored_blocks,
    float* maxima, std::uint32_t maxima_stride, const ScoreGroup<Rows>* groups, std::uint32_t strips) {
    index_score_wmma_panel<Rows, Batch, Packed, PanelScoreOutput::dense>(
        single, pooled_keys, scored_blocks, maxima, maxima_stride, groups, strips, nullptr, 0U);
}

template <unsigned Rows, bool Packed, PanelScoreOutput Output>
__global__ __launch_bounds__(128) void index_score_wmma_threshold_kernel(const void* keys,
    const ScoreGroup<Rows>* groups, unsigned strips, ThresholdScoreState* states, unsigned topk) {
    index_score_wmma_panel<Rows, true, Packed, Output>({}, keys, 0U, nullptr, 0U, groups, strips, states, topk);
}
template <unsigned Rows, bool Batch>
void launch_index_score_wmma(QsaRowsScoreViews<Rows> views, const void* keys, bool packed,
    unsigned max_blocks, float* maxima, unsigned maxima_stride, const ScoreGroup<Rows>* groups,
    unsigned count, hipStream_t stream) {
    using Tile = QsaPanelScoreTile;
    const auto launch = [&]<bool Packed>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(index_score_wmma_kernel<Rows, Batch, Packed>),
            dim3(Rows / Tile::panel_rows * count, Tile::chunks(max_blocks)), dim3(128), 0, stream,
            views, keys, max_blocks, maxima, maxima_stride, groups, Tile::strips(max_blocks));
    };
    if (packed) launch.template operator()<true>();
    else launch.template operator()<false>();
}

// One CTA owns 256 rows by 256 keys. Keep each 64-key strip in LDS while
// visiting up to 16 query panels. This bounds LDS and the live FP32 accumulator
// tile independently of the size of the ring slice.
__global__ __launch_bounds__(128) void index_score_wmma_tall_kernel(
    const ScoreGroup<QsaTallScoreTile::group_rows>* groups, unsigned count,
    const std::uint16_t* pooled_keys) {
#if STRIX_HAS_WMMA_BF16_W32
    using Tile = QsaTallScoreTile;
    const unsigned first = blockIdx.y * Tile::groups;
    const unsigned n = min(count - first, Tile::groups);
    unsigned scored_blocks = 0U;
    for (unsigned g = 0U; g < n; ++g) scored_blocks = max(scored_blocks, groups[first + g].blocks);
    const unsigned first_block = blockIdx.x * Tile::blocks;
    __shared__ __align__(32) std::uint16_t keys[64][136], query[16][136];
    for (unsigned strip = 0U; strip < Tile::blocks; strip += Tile::strip_blocks) {
        const unsigned base = first_block + strip;
        if (base >= scored_blocks) break;
        load_score_wmma_keys<true>(keys, pooled_keys, base, scored_blocks, threadIdx.x);
        for (unsigned g = 0U; g < n; ++g) {
            const auto& group = groups[first + g];
            if (base >= group.blocks) continue;
            for (unsigned r = 0U; r < Tile::group_rows; r += 16U)
                score_wmma_panel<Tile::group_rows, Tile::k_unroll>(group.views, keys, query, base, r, group.maxima,
                    group.maxima_stride, threadIdx.x);
        }
        __syncthreads(); // every wave has finished reading this key strip
    }
#else
    (void)groups; (void)count; (void)pooled_keys;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

inline void launch_index_score_wmma_tall(const ScoreGroup<QsaTallScoreTile::group_rows>* groups,
    unsigned count, const std::uint16_t* keys, unsigned max_blocks, hipStream_t stream) {
    using Tile = QsaTallScoreTile;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, index_score_wmma_tall_kernel,
        dim3(Tile::block_tiles(max_blocks), Tile::group_tiles(count)), dim3(128), 0, stream, groups, count, keys);
}
} // namespace qsa_flash

#pragma once
// TURBO prefill attention with relative bias and sinks: 64 query rows per head (4 waves x 16),
// 16-key tiles, BF16 WMMA for Q K^T and P V, online softmax in exp2 units, sink applied as sigmoid(lse - sink).
//
// Design: BLOCK_Q 64 / BLOCK_N 16 / 4 waves; Q pre-scaled by
// scale * log2(e) and rounded to BF16, P rounded to BF16 for the P V product, the unmasked far loop over the key blocks
// that no row of the tile can bias or mask, the masked near loop with the -inf guard (m_ref), and the sink as a
// multiplicative sigmoid(lse - sink) in the epilogue. Adapted to our operands: FP32 queries, the shared BF16 KV cache
// (contiguous slots or BF16 pages), the [row][head][backward distance] FP32 bias image (zero beyond its extent, as
// RelativeBiasRows) instead of the sheared table, our sliding-window mask (distance < window) and an un-gated FP32
// output (the output gate stays in the output projection). Not ported: the hybrid far path through an external SDPA
// (page gathering and a near-region merge) and the input preparation kernels.
//
// Lossy relative to EXACT (BF16 Q and P, different summation order): TURBO only, switch STRIX_HIP_TURBO_PREFILL_ATTN
// (default off). admit_tier refuses the switch outside --profile turbo.

#include "attn_core/kv_head_group.hpp"
#include "strix/env_flags.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace strix::attn_core::turbo_prefill {

inline constexpr unsigned kBlockQ = 64U;   // reference BLOCK_Q
inline constexpr unsigned kBlockN = 16U;   // reference BLOCK_N
inline constexpr unsigned kWaves = 4U;     // reference num_warps
inline constexpr unsigned kThreads = kWaves * 32U;
inline constexpr const char* kSwitch = "STRIX_HIP_TURBO_PREFILL_ATTN";
inline constexpr const char* kKvGroupSwitch = "STRIX_HIP_TURBO_PREFILL_KV_GROUP";

inline bool requested() { return env_flag_default_off(kSwitch); }

inline std::atomic<bool>& admitted_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}
inline std::atomic<bool>& kv_group_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}

// Called by the profile resolver once the tier is known (CLI, server and gate share it). The KV-group switch is a
// placement of the TURBO kernel (bit-identical to per-head dispatch), so it is admitted only together with it: an
// inert KV-group request is refused instead of silently ignored.
inline bool admit_tier(bool turbo_profile) {
    // A value a TURBO preset exported (Preset::tier_default) is that tier's member, not a request: another tier
    // resolved later in the same process reads it as off; a user setting outside TURBO is still refused.
    const bool on = requested() && (turbo_profile || !envcfg::exported_default(kSwitch));
    const bool grouped = envcfg::flag(kKvGroupSwitch, false, EnvFlagMatch::exact);
    if (on && !turbo_profile) throw std::invalid_argument(std::string(kSwitch) + "=1 requires --profile turbo");
    if (grouped && !on)
        throw std::invalid_argument(std::string(kKvGroupSwitch) + "=1 requires " + kSwitch + "=1 and --profile turbo");
    admitted_flag().store(on, std::memory_order_relaxed);
    kv_group_flag().store(grouped, std::memory_order_relaxed);
    return on;
}

inline bool enabled() { return admitted_flag().load(std::memory_order_relaxed); }
inline bool kv_group_requested() { return kv_group_flag().load(std::memory_order_relaxed); }

// The geometry the launch binds: query heads per KV head and head dim come from the adapter's prefill policy.
struct KvGroupPlacement {
    unsigned per_kv = 1U;
    unsigned dim = 0U;
    bool requested = false;
    bool gfx1151 = false;
    bool instantiated = false;  // a grouped kernel exists for this (dim, per_kv)
    // The query heads one block runs: per_kv when the grouped kernel applies, else 1 (per-head dispatch).
    [[nodiscard]] constexpr unsigned group() const {
        return instantiated ? relative_prefill_kv_group(requested, gfx1151, dim, per_kv) : 1U;
    }
};

// The receipt line of one placement (no trailing newline). Off keeps the incumbent text; on names the effective
// group derived from the geometry, or the per-head decline with the geometry that caused it.
inline std::string receipt_line(const KvGroupPlacement& p) {
    const std::string base = "attention route: turbo prefill (" + std::string(kSwitch) +
                             "=1, 64-row BF16 tiles, bias image)";
    if (!p.requested) return base;
    const std::string geometry = std::to_string(p.per_kv) + " query heads per KV head, head dim " +
                                 std::to_string(p.dim);
    const unsigned g = p.group();
    if (g > 1U)
        return "attention route: turbo prefill, KV group " + std::to_string(g) + " (" + geometry + ", " +
               kKvGroupSwitch + "=1)";
    return base + ", KV group 1: " + kKvGroupSwitch + "=1 declined (" + geometry +
           (p.gfx1151 ? ", gfx1151" : ", not gfx1151") + "; per-head dispatch)";
}

// One receipt line the first time the path binds a prefill launch (CLI, server and tests share it).
inline void receipt_once(const KvGroupPlacement& p) {
    static std::atomic<bool> printed{false};
    if (!printed.exchange(true, std::memory_order_relaxed)) std::fprintf(stderr, "%s\n", receipt_line(p).c_str());
}

// First key block of the masked near loop for the tile whose first query position is `first_pos`. Full attention
// (window 0): blocks below it hold keys with key + max(extent, 1) <= first_pos for every row of the tile (no bias, no
// causal mask: the reference far loop). Sliding window: the block of window_lo(first_pos) (the reference `lo`).
constexpr unsigned near_start_block(unsigned first_pos, unsigned extent, unsigned window) {
    if (window != 0U) return (first_pos >= window ? first_pos - window + 1U : 0U) / kBlockN;
    const unsigned e = extent == 0U ? 1U : extent;
    return first_pos + 1U > e ? (first_pos + 1U - e) / kBlockN : 0U;
}

// One past the last key of the tile at q0 (the reference `hi`), and its block bound (cdiv(hi, BLOCK_N)).
constexpr unsigned tile_key_end(unsigned first_position, unsigned rows, unsigned q0) {
    const unsigned end = first_position + rows, tile = first_position + q0 + kBlockQ;
    return tile < end ? tile : end;
}
constexpr unsigned end_block(unsigned key_end) { return (key_end + kBlockN - 1U) / kBlockN; }

}  // namespace strix::attn_core::turbo_prefill

#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/cache_rows.hpp"
#include "attn_core/paged_prepared_kv.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "attn_core/prepared_gqa_attention.hpp"
#include "attn_core/wmma_frag.hpp"
#include "strix/attn/kv_grouped_rows.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <span>
#include <type_traits>

namespace strix::attn_core::turbo_prefill {

struct Args {
    const float* queries;  // [row][head][Dim] FP32
    float* output;         // [row][head][Dim] FP32, un-gated
    const float* bias;     // [row][head][extent] FP32, natural units (nullptr or extent 0: no bias)
    const float* sinks;    // [row][head] FP32, natural units (nullptr: no sink)
    unsigned* failure;
    unsigned rows, heads, extent, first_position, window;
    float scale_log2;
};

// KV rows of the shared BF16 cache: contiguous slots (wrapped = position % slots).
struct SlotKv {
    const std::uint16_t* keys;
    const std::uint16_t* values;
    unsigned kv_heads, slots;
    bool wrapped;
    template <unsigned Dim>
    __device__ __forceinline__ const std::uint16_t* row(unsigned pos, bool value, unsigned kvh) const {
        const unsigned slot = wrapped ? pos % slots : pos;
        return (value ? values : keys) + (std::size_t(slot) * kv_heads + kvh) * Dim;
    }
};

// KV rows of BF16 pages (attn::kv_grouped_rows layout).
struct PagedKv {
    attn::kv_grouped_rows::Pages pages;
    unsigned kv_heads, ring;
    template <unsigned Dim>
    __device__ __forceinline__ const std::uint16_t* row(unsigned pos, bool value, unsigned kvh) const {
        namespace g = attn::kv_grouped_rows;
        const g::Row<kv::Form::bf16> layout{kv_heads, Dim};
        const auto* r = pages.row(g::physical_slot(pos, ring), value, layout.bytes());
        return reinterpret_cast<const std::uint16_t*>(layout.codes(r, kvh));
    }
};

namespace detail {

template <unsigned Dim, unsigned Heads>
struct Smem {
    tile::U4 k[kBlockN * (Dim / 8U)];                          // swizzled [key][Dim]
    alignas(16) std::uint16_t vt[Dim * kBlockN];               // [d][key]
    alignas(16) std::uint16_t p[Heads * kWaves][kBlockN * kBlockN]; // per wave [row][key]
};

__device__ __forceinline__ float row_max16(float x) {
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) x = fmaxf(x, __shfl_xor(x, off));
    return x;
}
__device__ __forceinline__ float row_sum16(float x) {
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) x += __shfl_xor(x, off);
    return x;
}

// Stage K (swizzled) and V^T of keys [key_begin, key_begin + 16); keys outside [lo, hi) read as zero.
template <unsigned Dim, unsigned Heads, class Kv>
__device__ __forceinline__ void stage(Smem<Dim, Heads>& s, const Kv& kv, unsigned kvh, unsigned key_begin,
                                      unsigned lo, unsigned hi) {
    constexpr unsigned pieces = Dim / 8U;
#pragma unroll
    for (unsigned i = threadIdx.x; i < kBlockN * pieces; i += Heads * kThreads) {
        const unsigned key = i / pieces, piece = i % pieces, pos = key_begin + key;
        tile::U4 kp{0, 0, 0, 0}, vp{0, 0, 0, 0};
        if (pos >= lo && pos < hi) {
            kp = *reinterpret_cast<const tile::U4*>(kv.template row<Dim>(pos, false, kvh) + 8U * piece);
            vp = *reinterpret_cast<const tile::U4*>(kv.template row<Dim>(pos, true, kvh) + 8U * piece);
        }
        s.k[tile::piece_slot(key, piece, pieces)] = kp;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            s.vt[(8U * piece + 2U * j) * kBlockN + key] = static_cast<std::uint16_t>(vp[j]);
            s.vt[(8U * piece + 2U * j + 1U) * kBlockN + key] = static_cast<std::uint16_t>(vp[j] >> 16U);
        }
    }
}

}  // namespace detail

template <unsigned Dim, unsigned Group, class Kv, unsigned Heads = 1U>
__global__ __launch_bounds__(Heads * kThreads) void bf16_relative_bias_prefill_kernel(Args a, Kv kv) {
    static_assert(Dim % 16U == 0U && Dim <= 256U);
    static_assert(Group % Heads == 0U);
    constexpr unsigned chunks = Dim / 16U, pieces = Dim / 8U;
    constexpr float kLog2e = 1.4426950408889634F, kLn2 = 0.6931471805599453F;
    __shared__ detail::Smem<Dim, Heads> sm;

    const unsigned q0 = blockIdx.y * kBlockQ;
    if (q0 >= a.rows) return;
    const unsigned wave = threadIdx.x >> 5U, lane = threadIdx.x & 31U, half = lane >> 4U, col = lane & 15U;
    const unsigned head = blockIdx.x * Heads + wave / kWaves;
    const unsigned kvh = blockIdx.x / (Group / Heads);
    const unsigned row0 = q0 + 16U * (wave % kWaves);

    // A operand: lane holds query row col, d 16c..16c+15, pre-scaled and rounded to BF16 (reference q_scaled).
    tile::Frag qf[chunks];
    {
        const unsigned r = row0 + col;
        const bool ok = r < a.rows;
        const float* q = a.queries + (std::size_t(ok ? r : 0U) * a.heads + head) * Dim;
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c) {
            unsigned w[8];
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const float x0 = ok ? q[16U * c + 2U * j] * a.scale_log2 : 0.0F;
                const float x1 = ok ? q[16U * c + 2U * j + 1U] * a.scale_log2 : 0.0F;
                w[j] = tile::pack2<tile::Operand::bf16>(x0, x1);
            }
            __builtin_memcpy(&qf[c], w, sizeof(w));
        }
    }

    const unsigned first_pos = a.first_position + q0;
    const unsigned hi = tile_key_end(a.first_position, a.rows, q0);
    const unsigned lo = a.window != 0U ? (first_pos >= a.window ? first_pos - a.window + 1U : 0U) : 0U;
    const unsigned near_begin = near_start_block(first_pos, a.bias ? a.extent : 0U, a.window);
    const unsigned blocks = end_block(hi);

    float m[8], l[8];
    tile::Acc o[chunks];
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) { m[e] = -INFINITY; l[e] = 0.0F; }
#pragma unroll
    for (unsigned c = 0; c < chunks; ++c) o[c] = tile::acc_zero();

    const auto step = [&](unsigned blk, auto near_tag) {
        constexpr bool near = decltype(near_tag)::value;
        const unsigned key_begin = blk * kBlockN;
        __syncthreads();
        detail::stage<Dim>(sm, kv, kvh, key_begin, lo, hi);
        __syncthreads();
        tile::Acc s = tile::acc_zero();
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c)
            s = tile::mma<tile::Operand::bf16>(qf[c], tile::frag_swz(sm.k, col, c, pieces), s);
        const unsigned key = key_begin + col;
        float alpha[8];
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            float x = s[e];
            if constexpr (near) {
                const unsigned qrow = row0 + 2U * e + half, pos = a.first_position + qrow;
                const bool valid = qrow < a.rows && key < hi && key <= pos && (a.window == 0U || pos - key < a.window);
                if (valid && a.bias && pos - key < a.extent)
                    x += a.bias[(std::size_t(qrow) * a.heads + head) * a.extent + (pos - key)] * kLog2e;
                x = valid ? x : -INFINITY;
            }
            const float m_new = fmaxf(m[e], detail::row_max16(x));
            const float m_ref = near && m_new == -INFINITY ? 0.0F : m_new;
            alpha[e] = exp2f(m[e] - m_ref);
            const float p = exp2f(x - m_ref);
            l[e] = l[e] * alpha[e] + detail::row_sum16(p);
            m[e] = m_new;
            sm.p[wave][(2U * e + half) * kBlockN + col] = tile::to_bf16(p);
        }
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) o[c][e] *= alpha[e];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
        const tile::Frag pf = tile::frag32(&sm.p[wave][col * kBlockN]);
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c)
            o[c] = tile::mma<tile::Operand::bf16>(pf, tile::frag32(&sm.vt[(16U * c + col) * kBlockN]), o[c]);
    };
    using Far = std::false_type;
    using Near = std::true_type;
    if (a.window == 0U) {
        for (unsigned blk = 0; blk < near_begin; ++blk) step(blk, Far{});
    }
    for (unsigned blk = near_begin; blk < blocks; ++blk) step(blk, Near{});

    bool bad = false;
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) {
        const unsigned qrow = row0 + 2U * e + half;
        if (qrow >= a.rows) continue;
        const bool has = l[e] > 0.0F;
        const float inv = 1.0F / (has ? l[e] : 1.0F);
        float gate = 1.0F;
        if (a.sinks) {
            const float lse = has ? (m[e] + log2f(l[e])) * kLn2 : -INFINITY;
            const float sink = a.sinks[std::size_t(qrow) * a.heads + head];
            gate = 1.0F / (1.0F + exp2f(-(lse - sink) * kLog2e));
        }
        float* out = a.output + (std::size_t(qrow) * a.heads + head) * Dim;
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c) {
            const float y = o[c][e] * inv * gate;
            bad = bad || !std::isfinite(y);
            out[16U * c + col] = y;
        }
    }
    if (bad) atomicOr(a.failure, 1U);
}

// The incumbent prefill entry with this kernel in place of the flash: same K/V append (contiguous rows or BF16
// pages), same geometry admission (Policy = the incumbent prefill policy, which supplies Dim, Group and kScaleLog2),
// same finite scan for unchecked producers.
template <class Policy, bool ProducersCheckBiasAndSinks = false>
hipError_t append_turbo_prefill(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                const PreparedGqaAttentionRows& rows, const dense::PreparedBf16Cache& cache,
                                unsigned* failure, hipStream_t stream, bool kv_written = false,
                                attn::kv_grouped_rows::Pages pages = {}, kv::Form form = kv::Form::bf16) {
    constexpr unsigned dim = Policy::Shape::dim, group = Policy::Shape::group;
    const auto bound = dense::bind_prepared_bf16<Policy>(kv_heads, window, relative_extent, rows, cache, failure);
    if (!Policy::valid_geometry(bound) || !rows.output || (pages && form != kv::Form::bf16) ||
        (!pages && (!cache.keys || !cache.values)))
        return hipErrorInvalidValue;
    const unsigned heads = kv_heads * group;
    if (!kv_written) {
        hipError_t status = hipSuccess;
        if (pages) {
            const paged_kv::Append store{pages, rows.keys, rows.values, rows.first_position, rows.count,
                                         kv_heads, dim, cache.slots, cache.wrapped, failure};
            if (!paged_kv::valid(store)) return hipErrorInvalidValue;
            status = paged_kv::enqueue<kv::Form::bf16>(store, stream, nullptr);
        } else {
            const unsigned width = kv_heads * dim;
            const attn::cache_rows::Rows layout{width, cache.wrapped ? cache.slots : 0U};
            status = attn_core::cache_rows::store_pair(
                {rows.keys, width, nullptr, rows.first_position, rows.count, layout, cache.keys, failure},
                {rows.values, width, nullptr, rows.first_position, rows.count, layout, cache.values, failure},
                stream);
        }
        if (status != hipSuccess) return status;
    }
    const Args args{rows.queries, rows.output, relative_extent ? rows.relative_logits : nullptr, rows.sinks,
                    failure, rows.count, heads, relative_extent, rows.first_position, window, Policy::kScaleLog2};
    KvGroupPlacement geometry{group, dim, kv_group_requested(), false, dim == 128U && group == 3U};
    if (geometry.requested)
        geometry.gfx1151 = hip::arch::target_from_name(hip::arch::detail::current_device_caps().arch) ==
                           hip::arch::Target::Gfx1151;
    const unsigned placement = geometry.group();
    receipt_once(geometry);
    const dim3 grid{heads / placement, (rows.count + kBlockQ - 1U) / kBlockQ, 1U};
    const auto launch = [&]<class Kv>(const Kv& kv) {
        if constexpr (dim == 128U && group == 3U) {
            if (placement == group) {
                bf16_relative_bias_prefill_kernel<dim, group, Kv, group><<<grid, group * kThreads, 0, stream>>>(args, kv);
                return;
            }
        }
        bf16_relative_bias_prefill_kernel<dim, group, Kv><<<grid, kThreads, 0, stream>>>(args, kv);
    };
    if (pages) {
        launch(PagedKv{pages, kv_heads, cache.wrapped ? cache.slots : 0U});
    } else {
        launch(SlotKv{cache.keys, cache.values, kv_heads, cache.slots, cache.wrapped});
    }
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    if constexpr (!ProducersCheckBiasAndSinks) {
        return enqueue_validate_prepared_finite(rows, heads, kv_heads, dim, relative_extent, failure, stream);
    }
    return hipSuccess;
}

}  // namespace strix::attn_core::turbo_prefill
#endif

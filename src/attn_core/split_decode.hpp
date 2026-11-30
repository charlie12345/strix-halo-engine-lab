#pragma once
// Shared HIP split-K decode attention over a dense causal GQA cache (FAST family; backend-neutral plan
// strix/attn/split_decode_plan.hpp, KV-form trait src/attn_core/shadow_kv_read.hpp, contract strix/attn/cache_shadow.hpp).
//
// Why: the exact decode walk (dense_decode.hpp attend_kernel) gives each (kv head, pair block) one block whose 8 waves
// walk every position in series; a 1-row step launches a few blocks per kv head and reads the cache at a fraction of the
// memory bandwidth (latency-bound). Here every (row, kv head, Tile absolute positions) is one block, so a step at context
// L launches rows x kv_heads x L / Tile blocks and the step is bound by the bytes it reads; the Int8G16 read form
// (kv-shadow-i8g16-v1, 1.125 B per element instead of 2) shortens it further.
//
// Read forms (template trait, never a model-local copy):
//   Read::bf16  the BF16 cache [position][kv_head][Dim] itself (differs from the exact walk only by summation order).
//   Read::kv8   the Int8G16 shadow of that cache at the same element index (scales per 16 features), written from the
//               BF16 rows by attn_core/cache_shadow.hpp mirror_i8g16_bf16 (the same writer after prefill and decode).
//   Read::i4    the Int4G16 shadow (kv-shadow-i4g16-v1, 0.625 B per element), writer mirror_q4_bf16<Form::i4>.
//   Read::fp4   the Fp4G16 shadow (values of kv-nvfp4-g16-row-pow2-v1, 0.625 B per element), mirror_q4_bf16<Form::fp4>;
//   Read::k8v4  Int8G16 keys and Int4G16 values (0.875 B per element on average), mirror_q4_bf16<Form::k8v4>.
//               gfx1151 has no FP4 unit: codes are decoded in registers (nibble table, exact power-of-two scale).
// Contract (FAST: bits depend on Tile and on this order, never on the row count, the window or the launch):
//   split  per (row, kv head, tile): wave w scores keys w, w + 8, ... of the tile; lane l holds features
//          [Dim/32 l, +Dim/32) of the key and of each of the Group query heads; score = FP32 fma chain over the lane's
//          features, the xor butterfly 16, 8, 4, 2, 1, times `scale`. Wave h < Group then forms head h's tile maximum
//          (lane-strided, xor tree), exp(s - m) and the denominator (lane-strided in key order, xor tree). Values: wave w
//          owns features [Dim/8 w, +Dim/8), lane l the Dim/32 features (l mod 4) of them over keys l/4, l/4 + 8, ... in
//          order; the eight key subsets are added by the xor tree 4, 8, 16. Partials per (row, kv head, tile):
//          maxima[Group], denominators[Group], values[Group][Dim].
//   merge  per (row, query head, 32-feature slice): M = max of the row's tile maxima (thread-strided, xor tree, waves in
//          order); w_t = exp(m_t - M); L = sum w_t l_t (same order); wave w sums w_t O_t over tiles w, w + 8, ... in
//          order (lane = feature), the eight wave sums are added in wave order; out = O / L, then the optional sigmoid
//          output gate 1 / (1 + exp(-g)).
// Home: shared (backend core, attn_core): Dim, Group and Tile are template parameters; no model names.
#include <hip/hip_runtime.h>

#include "attn_core/shadow_kv_read.hpp"
#include "core/wave_uniform.hpp"
#include "strix/attn/cache_shadow.hpp"
#include "strix/attn/kv_bf16_window.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strix::attn_core::split_decode {
namespace cs = strix::attn::cache_shadow;

enum class Read : std::uint32_t { bf16 = 0, kv8 = 1, i4 = 2, fp4 = 3, k8v4 = 4 };
// Shadow form a read takes (Form::none for the BF16 cache).
constexpr cs::Form shadow_form(Read r) {
    return r == Read::kv8 ? cs::Form::kv8 : r == Read::i4 ? cs::Form::i4 : r == Read::fp4 ? cs::Form::fp4
           : r == Read::k8v4 ? cs::Form::k8v4 : cs::Form::none;
}
inline constexpr unsigned threads = 256U, waves = threads / 32U;

// K / V of one attention layer. `width` = kv_heads * Dim (row stride of the cache and of the shadow) for both forms.
struct Kv {
    const std::uint16_t* k = nullptr;  // BF16 cache [position][kv_head][Dim]
    const std::uint16_t* v = nullptr;
    cs::ShadowRead shadow{};           // shadow reads: codes and scales at the same element index; shadow.width = width
};

struct Args {
    unsigned rows = 0, heads = 0, kv_heads = 0, pos0 = 0;  // row r attends to keys [0, pos0 + r]
    float scale = 0.0F;                                    // score scale
    const float* gate = nullptr;                           // optional sigmoid gate[(row * heads + head) * gate_stride + d]
    unsigned gate_stride = 0;
    // Shadow read precision policy (every shadow form; shared, tile-granular, depends only on the row's position): a tile
    // that holds a key below bf16_head (sink rows) or one of the row's last bf16_tail keys (recent rows) is read from the
    // BF16 cache; the other tiles read the shadow. 0 / 0 = every tile from the shadow. Ignored by Read::bf16.
    unsigned bf16_head = 0, bf16_tail = 0;
};

template <unsigned Dim, unsigned Group>
inline constexpr unsigned partial_floats = 2U * Group + Group * Dim;
// Tiles of the window's last row (the split grid's y); the merge of row r reads tiles [0, (pos0 + r) / Tile].
template <unsigned Tile>
constexpr unsigned tiles(const Args& a) {
    return (a.pos0 + a.rows - 1U) / Tile + 1U;
}
// Scratch floats of the partials of `rows` rows whose last key is below `positions`.
template <unsigned Dim, unsigned Group, unsigned Tile>
constexpr std::size_t scratch_floats(unsigned rows, unsigned kv_heads, std::uint64_t positions) {
    return std::size_t(rows) * kv_heads * std::size_t((positions + Tile - 1U) / Tile) * partial_floats<Dim, Group>;
}

// Raw operands of one lane (Count features) issued ahead of their use, then decoded.
template <unsigned Count, Read R>
struct Raw {
    uint4 a, b;
    unsigned short scale;
};
template <unsigned Count, Read R, bool Value>
__device__ inline Raw<Count, R> fetch(const Kv& kv, std::uint64_t p, unsigned at) {
    static_assert(Count == 8U || Count == 16U);
    Raw<Count, R> raw{};
    if constexpr (R == Read::bf16) {
        const std::uint16_t* src = (Value ? kv.v : kv.k) + std::size_t(p) * kv.shadow.width + at;
        raw.a = *reinterpret_cast<const uint4*>(src);
        if constexpr (Count == 16U)
            raw.b = *reinterpret_cast<const uint4*>(src + 8U);
    } else {
        const auto s = shadow_kv::fetch_raw<Count, cs::plane_form(shadow_form(R), Value)>(kv.shadow, p, Value, at);
        raw.a = s.a;
        raw.b = s.b;
        raw.scale = s.scale;
    }
    return raw;
}
template <unsigned Count, Read R, bool Value>
__device__ inline void decode(const Raw<Count, R>& raw, float (&out)[Count]) {
    if constexpr (R == Read::bf16) {
        const unsigned w[8] = {raw.a.x, raw.a.y, raw.a.z, raw.a.w, raw.b.x, raw.b.y, raw.b.z, raw.b.w};
#pragma unroll
        for (unsigned i = 0; i < Count / 2U; ++i) {
            out[2U * i] = __builtin_bit_cast(float, w[i] << 16U);
            out[2U * i + 1U] = __builtin_bit_cast(float, w[i] & 0xffff0000U);
        }
    } else {
        constexpr auto format = cs::plane_form(shadow_form(R), Value);
        shadow_kv::RawKv<Count, format> s{};
        s.a = raw.a;
        s.b = raw.b;
        s.scale = raw.scale;
        shadow_kv::decode_raw<Count, format>(s, out);
    }
}

// q [row][head][Dim] FP32 (normed / rotated); partials [row][kv head][tile stride = gridDim.y][partial_floats].
template <unsigned Dim, unsigned Group, unsigned Tile, Read R>
__device__ inline void split_body(const Args& a, const float* q, const Kv& kv, float* partials, float (&prob)[Group][Tile]) {
#pragma clang fp contract(off)  // the bits do not depend on the translation unit's contraction option
    constexpr unsigned per_lane = Dim / 32U;
    static_assert(per_lane == 8U || per_lane == 16U, "Dim 256 or 512");
    static_assert(Group >= 1U && Group <= waves && Tile % 32U == 0U);
    constexpr unsigned stride = partial_floats<Dim, Group>;
    const unsigned row = blockIdx.x / a.kv_heads, kvh = blockIdx.x % a.kv_heads, tile = blockIdx.y;
    const std::uint64_t begin = std::uint64_t(tile) * Tile, last = std::uint64_t(a.pos0) + row;
    if (begin > last)
        return;  // the merge reads only the tiles of keys [0, pos0 + row]
    const unsigned count = last + 1U - begin < Tile ? unsigned(last + 1U - begin) : Tile;
    const unsigned lane = threadIdx.x % 32U, wave = core::wave_index(threadIdx.x);
    float* out = partials + (std::size_t(row) * a.kv_heads + kvh) * gridDim.y * std::size_t(stride) + std::size_t(tile) * stride;
    {
        constexpr unsigned batch = 4U;  // keys of one wave in flight
        float query[Group][per_lane];
        const float* qrow = q + (std::size_t(row) * a.heads + kvh * Group) * Dim + per_lane * lane;
#pragma unroll
        for (unsigned h = 0; h < Group; ++h)
#pragma unroll
            for (unsigned i = 0; i < per_lane; ++i)
                query[h][i] = qrow[h * Dim + i];
        const unsigned at = kvh * Dim + per_lane * lane;
        for (unsigned j0 = wave; j0 < count; j0 += batch * waves) {
            Raw<per_lane, R> raw[batch];
#pragma unroll
            for (unsigned b = 0; b < batch; ++b)
                if (j0 + b * waves < count)
                    raw[b] = fetch<per_lane, R, false>(kv, begin + j0 + b * waves, at);
#pragma unroll
            for (unsigned b = 0; b < batch; ++b) {
                const unsigned j = j0 + b * waves;
                if (j >= count)
                    continue;  // wave-uniform
                float key[per_lane];
                decode<per_lane, R, false>(raw[b], key);
                float s[Group];
#pragma unroll
                for (unsigned h = 0; h < Group; ++h) {
                    s[h] = 0.0F;
#pragma unroll
                    for (unsigned i = 0; i < per_lane; ++i)
                        s[h] = __builtin_fmaf(query[h][i], key[i], s[h]);
                }
#pragma unroll
                for (unsigned o = 16U; o > 0U; o >>= 1U)
#pragma unroll
                    for (unsigned h = 0; h < Group; ++h)
                        s[h] += __shfl_xor(s[h], int(o), 32);
                if (lane == 0U)
#pragma unroll
                    for (unsigned h = 0; h < Group; ++h)
                        prob[h][j] = s[h] * a.scale;
            }
        }
    }
    __syncthreads();
    if (wave < Group) {
        const unsigned h = wave;
        float m = -INFINITY;
        for (unsigned j = lane; j < count; j += 32U)
            m = fmaxf(m, prob[h][j]);
#pragma unroll
        for (unsigned o = 16U; o > 0U; o >>= 1U)
            m = fmaxf(m, __shfl_xor(m, int(o), 32));
        float l = 0.0F;
        for (unsigned j = lane; j < count; j += 32U) {
            const float e = expf(prob[h][j] - m);
            prob[h][j] = e;
            l += e;
        }
#pragma unroll
        for (unsigned o = 16U; o > 0U; o >>= 1U)
            l += __shfl_xor(l, int(o), 32);
        if (lane == 0U) {
            out[h] = m;
            out[Group + h] = l;
        }
    }
    __syncthreads();
    {
        constexpr unsigned per_wave = Dim / waves, batch = 2U;
        const unsigned sub = lane % 4U, first = lane / 4U;
        const unsigned at = kvh * Dim + wave * per_wave + sub * per_lane;
        float acc[Group][per_lane];
#pragma unroll
        for (unsigned h = 0; h < Group; ++h)
#pragma unroll
            for (unsigned e = 0; e < per_lane; ++e)
                acc[h][e] = 0.0F;
        for (unsigned j0 = first; j0 < count; j0 += 8U * batch) {
            Raw<per_lane, R> raw[batch];
#pragma unroll
            for (unsigned b = 0; b < batch; ++b)
                if (j0 + 8U * b < count)
                    raw[b] = fetch<per_lane, R, true>(kv, begin + j0 + 8U * b, at);
#pragma unroll
            for (unsigned b = 0; b < batch; ++b) {
                const unsigned j = j0 + 8U * b;
                if (j >= count)
                    continue;
                float v[per_lane];
                decode<per_lane, R, true>(raw[b], v);
#pragma unroll
                for (unsigned h = 0; h < Group; ++h) {
                    const float w = prob[h][j];
#pragma unroll
                    for (unsigned e = 0; e < per_lane; ++e)
                        acc[h][e] = __builtin_fmaf(w, v[e], acc[h][e]);
                }
            }
        }
#pragma unroll
        for (unsigned o = 4U; o <= 16U; o <<= 1U)
#pragma unroll
            for (unsigned h = 0; h < Group; ++h)
#pragma unroll
                for (unsigned e = 0; e < per_lane; ++e)
                    acc[h][e] += __shfl_xor(acc[h][e], int(o), 32);
        if (lane < 4U)
#pragma unroll
            for (unsigned h = 0; h < Group; ++h)
#pragma unroll
                for (unsigned e = 0; e < per_lane; ++e)
                    out[2U * Group + h * Dim + wave * per_wave + sub * per_lane + e] = acc[h][e];
    }
}

template <unsigned Dim, unsigned Group, unsigned Tile, Read R>
__global__ void __launch_bounds__(threads) split_kernel(Args a, const float* q, Kv kv, float* partials) {
    __shared__ float prob[Group][Tile];
    if constexpr (R != Read::bf16) {
        const std::uint64_t begin = std::uint64_t(blockIdx.y) * Tile, last = std::uint64_t(a.pos0) + blockIdx.x / a.kv_heads;
        if (strix::attn::KvBf16Window{a.bf16_head, a.bf16_tail}.reads_bf16(begin, last, Tile)) {
            split_body<Dim, Group, Tile, Read::bf16>(a, q, kv, partials, prob);
            return;
        }
    }
    split_body<Dim, Group, Tile, R>(a, q, kv, partials, prob);
}

// ctx [row][head][Dim] FP32; tiles_stride = the split grid's y.
template <unsigned Dim, unsigned Group, unsigned Tile>
__global__ void __launch_bounds__(threads) merge_kernel(Args a, unsigned tiles_stride, const float* partials, float* ctx) {
#pragma clang fp contract(off)  // the bits do not depend on the translation unit's contraction option
    constexpr unsigned stride = partial_floats<Dim, Group>;
    const unsigned row = blockIdx.x / a.heads, head = blockIdx.x % a.heads, slice = blockIdx.y;
    const unsigned kvh = head / Group, h = head % Group;
    const unsigned count = (a.pos0 + row) / Tile + 1U;
    const float* base = partials + (std::size_t(row) * a.kv_heads + kvh) * tiles_stride * std::size_t(stride);
    const unsigned lane = threadIdx.x % 32U, wave = core::wave_index(threadIdx.x);
    __shared__ float red[waves];
    __shared__ float sums[waves][32];
    float m = -INFINITY;
    for (unsigned t = threadIdx.x; t < count; t += threads)
        m = fmaxf(m, base[std::size_t(t) * stride + h]);
#pragma unroll
    for (unsigned o = 16U; o > 0U; o >>= 1U)
        m = fmaxf(m, __shfl_xor(m, int(o), 32));
    if (lane == 0U)
        red[wave] = m;
    __syncthreads();
    float M = red[0];
#pragma unroll
    for (unsigned w = 1; w < waves; ++w)
        M = fmaxf(M, red[w]);
    __syncthreads();  // red is reused below
    float l = 0.0F;
    for (unsigned t = threadIdx.x; t < count; t += threads) {
        const float* pt = base + std::size_t(t) * stride;
        l += expf(pt[h] - M) * pt[Group + h];
    }
#pragma unroll
    for (unsigned o = 16U; o > 0U; o >>= 1U)
        l += __shfl_xor(l, int(o), 32);
    if (lane == 0U)
        red[wave] = l;
    const unsigned d = slice * 32U + lane;
    float o_sum = 0.0F;
    for (unsigned t = wave; t < count; t += waves) {
        const float* pt = base + std::size_t(t) * stride;
        o_sum += expf(pt[h] - M) * pt[2U * Group + h * Dim + d];
    }
    sums[wave][lane] = o_sum;
    __syncthreads();
    if (wave == 0U) {
        float L = 0.0F, O = 0.0F;
#pragma unroll
        for (unsigned w = 0; w < waves; ++w) {
            L += red[w];
            O += sums[w][lane];
        }
        float y = O / L;
        if (a.gate != nullptr)
            y *= 1.0F / (1.0F + expf(-a.gate[(std::size_t(row) * a.heads + head) * a.gate_stride + d]));
        ctx[(std::size_t(row) * a.heads + head) * Dim + d] = y;
    }
}

// One decode / verify window: q [rows][heads][Dim] prepared, the cache rows [0, pos0 + rows) written (and, for kv8,
// mirrored for a shadow read), partials >= scratch_floats(rows, kv_heads, pos0 + rows) floats.
template <unsigned Dim, unsigned Group, unsigned Tile>
inline void attend(const Args& a, const float* q, const Kv& kv, Read read, float* partials, float* ctx, hipStream_t stream) {
    const unsigned t = tiles<Tile>(a);
    const dim3 split_grid(a.rows * a.kv_heads, t), merge_grid(a.rows * a.heads, Dim / 32U);
    if (read == Read::kv8)
        split_kernel<Dim, Group, Tile, Read::kv8><<<split_grid, threads, 0, stream>>>(a, q, kv, partials);
    else if (read == Read::i4)
        split_kernel<Dim, Group, Tile, Read::i4><<<split_grid, threads, 0, stream>>>(a, q, kv, partials);
    else if (read == Read::fp4)
        split_kernel<Dim, Group, Tile, Read::fp4><<<split_grid, threads, 0, stream>>>(a, q, kv, partials);
    else if (read == Read::k8v4)
        split_kernel<Dim, Group, Tile, Read::k8v4><<<split_grid, threads, 0, stream>>>(a, q, kv, partials);
    else
        split_kernel<Dim, Group, Tile, Read::bf16><<<split_grid, threads, 0, stream>>>(a, q, kv, partials);
    merge_kernel<Dim, Group, Tile><<<merge_grid, threads, 0, stream>>>(a, t, partials, ctx);
}

}  // namespace strix::attn_core::split_decode

// Decode / verify attention over an NVFP4 K/V shadow of the BF16 cache (FAST class; contract strix/attn/kv_nvfp4_decode.hpp).
//
// Writer: kv_shadow_nvfp4 / kv_shadow_nvfp4_rows run the shared row codec body (lowprec/kv_q_pack.cuh pack_head, the
// statements of strix/session/kv_row_codec.hpp) once per (position, kv head, plane) warp, so the stored bytes are the values
// of kv-nvfp4-g16-row-pow2-v1 of the BF16 rows.
//
// Reader: split-K walk, one block (8 warps) per (absolute tile of 256 keys, kv head, row); the block scores the tile for the
// G query heads of the kv head, forms the tile maximum and denominator, accumulates P V and writes partials; an ordered
// merge over the tiles of the row follows (the gate is applied there). Codes are decoded in registers (E2M1 * E4M3 multiplier
// * outer power of two, exact in FP32): at one decode row the read is bandwidth bound, so no FP4 tensor-core operand is
// needed and Q stays FP32. A tile holding a sink key or one of the row's recent keys is read from the BF16 cache.
//   scores  warp w handles keys w, w + 8, ... of the tile; lane l holds the features [PER l, PER l + PER) of the key and of
//           each of the G query heads; score = fma chain over the lane's features, xor butterfly 16 .. 1, times scale.
//   softmax warp g < G: lane-strided maximum (xor tree), exp(s - m), lane-strided denominator (xor tree).
//   values  warp w owns keys w, w + 8, ...; lane l the features of its slice; the eight warp sums are added as
//           ((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7)) in that order.
// Int4G16 trait (KvShadowNvfp4::int4, --kv int4): the same writer grid and reader body; the writer runs the shared
// cache_shadow::encode_group4 (one lane per 16-feature group) and the reader decodes signed nibbles times the half group scale
// (cache_shadow::Int4G16 statements), the values of kv-shadow-i4g16-v1 (the HIP Form::i4 shadow) of the BF16 rows.
// Bits depend only on the row's position and the tile size, never on the row count, the capacity or the launch.
#include "strix/cuda_core/attention.hpp"

#include <algorithm>
#include <cstdint>

#include "common.cuh"
#include "lowprec/kv_q_pack.cuh"
#include "strix/attn/kv_nvfp4_decode.hpp"
#include "strix/kv_storage.hpp"

namespace strix::cuda_core {
namespace {

namespace kn = strix::attn::kv_nvfp4;
namespace pack = strix::cuda::core::lowprec::kv_q_pack;
constexpr unsigned TILE = kn::tile, WARPS = 8, THREADS = WARPS * 32;

struct DecodeRows {
    const std::uint32_t* pos0;  // device scalar: row r sits at *pos0 + r
    const std::uint32_t* pos;   // optional per-row positions (RowMap::pos)
};
__device__ __forceinline__ std::uint32_t row_pos(const DecodeRows& rp, std::uint32_t r) { return rp.pos != nullptr ? rp.pos[r] : *rp.pos0 + r; }

[[nodiscard]] std::optional<kv::PlaneLayout> layout_of(const AttentionDims& d, bool int4) {
    if (int4) return kn::int4_layout(d.kv_heads, d.head_dim, d.max_positions);
    return kv::plane_layout(kn::form, {d.kv_heads, d.head_dim}, d.max_positions);
}

// One warp per (position slot i, kv head, plane): the shared codec body on that head row.
__global__ void __launch_bounds__(32) shadow_kernel(AttentionDims d, const std::uint16_t* kc, const std::uint16_t* vc, kv::PlaneLayout lay,
                                                    std::uint8_t* kb, std::uint8_t* vb, unsigned* failure, std::uint32_t pos_begin,
                                                    DecodeRows rp, bool by_rows, bool int4, bool rne) {
    const std::uint32_t item = blockIdx.x, plane = item & 1U, h = (item >> 1U) % d.kv_heads, i = (item >> 1U) / d.kv_heads;
    const std::uint32_t position = by_rows ? row_pos(rp, i) : pos_begin + i;
    if (position >= d.max_positions) return;
    const std::size_t row = static_cast<std::size_t>(h) * d.max_positions + position;
    std::uint8_t* base = plane == 0U ? kb : vb;
    const std::uint16_t* src = (plane == 0U ? kc : vc) + row * d.head_dim;
    auto* scales = base + lay.scale_offset + row * lay.row.scales;
    if (int4) {  // lane l: group l of the head row (Int4G16, the shared encode_group4 body)
        const unsigned lane = threadIdx.x;
        if (lane * kn::group >= d.head_dim) return;
        float x[kn::group];
#pragma unroll
        for (unsigned j = 0; j < kn::group; ++j) x[j] = __uint_as_float(static_cast<std::uint32_t>(src[lane * kn::group + j]) << 16U);
        std::uint16_t scale = 0;
        const unsigned f = strix::attn::cache_shadow::encode_group4(x, base + row * lay.row.codes + lane * (kn::group / 2U), scale);
        reinterpret_cast<std::uint16_t*>(scales)[lane] = scale;
        if (f != 0U) atomicOr(failure, f);
        return;
    }
    auto* outer = reinterpret_cast<float*>(base + lay.outer_offset) + row;
    if (rne)
        pack::detail::pack_head<kv::Form::nvfp4_g16_row, true, true>(src, d.head_dim, base + row * lay.row.codes, scales, outer, failure);
    else
        pack::detail::pack_head<kv::Form::nvfp4_g16_row, true>(src, d.head_dim, base + row * lay.row.codes, scales, outer, failure);
}

template <unsigned PER>
__device__ __forceinline__ void load_bf16(const std::uint16_t* p, float (&x)[PER]) {
    std::uint32_t w[PER / 2];
    if constexpr (PER == 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        w[0] = u.x, w[1] = u.y, w[2] = u.z, w[3] = u.w;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        w[0] = u.x, w[1] = u.y;
    }
#pragma unroll
    for (unsigned i = 0; i < PER / 2; ++i) {
        x[2 * i] = __uint_as_float(w[i] << 16U);
        x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000U);
    }
}

// The lane's PER features of head row `row` from the shadow plane.
template <unsigned PER>
__device__ __forceinline__ void load_nvfp4(const std::uint8_t* base, const kv::PlaneLayout& lay, std::size_t row, unsigned lane, float (&x)[PER]) {
    std::uint32_t cw;
    const std::uint8_t* codes = base + row * lay.row.codes + lane * (PER / 2U);
    if constexpr (PER == 8) cw = *reinterpret_cast<const std::uint32_t*>(codes);
    else cw = *reinterpret_cast<const std::uint16_t*>(codes);
    const std::uint8_t sc = base[lay.scale_offset + row * lay.row.scales + (lane * PER) / kn::group];
    const float outer = reinterpret_cast<const float*>(base + lay.outer_offset)[row];
    const float mult = kn::group_multiplier(sc, outer);
#pragma unroll
    for (unsigned e = 0; e < PER; ++e) x[e] = kn::value((cw >> (4U * e)) & 15U, mult);
}
// The lane's PER features of head row `row` from an Int4G16 plane (PER <= 16: one half scale per lane).
template <unsigned PER>
__device__ __forceinline__ void load_int4(const std::uint8_t* base, const kv::PlaneLayout& lay, std::size_t row, unsigned lane, float (&x)[PER]) {
    static_assert(PER <= kn::group && kn::group % PER == 0U);
    std::uint32_t cw;
    const std::uint8_t* codes = base + row * lay.row.codes + lane * (PER / 2U);
    if constexpr (PER == 8) cw = *reinterpret_cast<const std::uint32_t*>(codes);
    else cw = *reinterpret_cast<const std::uint16_t*>(codes);
    const auto* sc = reinterpret_cast<const std::uint16_t*>(base + lay.scale_offset + row * lay.row.scales);
    const float scale = strix::attn::cache_shadow::f16_decode(sc[(lane * PER) / kn::group]);
#pragma unroll
    for (unsigned e = 0; e < PER; ++e) x[e] = kn::int4_value((cw >> (4U * e)) & 15U, scale);
}
template <unsigned PER, bool I4>
__device__ __forceinline__ void load_shadow(const std::uint8_t* base, const kv::PlaneLayout& lay, std::size_t row, unsigned lane, float (&x)[PER]) {
    if constexpr (I4) load_int4<PER>(base, lay, row, lane, x);
    else load_nvfp4<PER>(base, lay, row, lane, x);
}

template <unsigned D, unsigned G, bool I4>
__global__ void __launch_bounds__(THREADS, 2)
    split_kernel(AttentionDims d, const float* q, GroupedView qv, const std::uint16_t* kc, const std::uint16_t* vc, kv::PlaneLayout lay,
                 const std::uint8_t* kb, const std::uint8_t* vb, DecodeRows rp, float* partials, std::uint32_t max_tiles) {
    constexpr unsigned PER = D / 32U;
    __shared__ float prob[G * TILE];
    __shared__ float red[4 * G * D];
    const std::uint32_t t = blockIdx.x, h = blockIdx.y, r = blockIdx.z;
    const std::uint32_t last = row_pos(rp, r);
    const std::uint64_t begin = static_cast<std::uint64_t>(t) * TILE;
    if (begin > last) return;
    const std::uint32_t n = static_cast<std::uint32_t>(last + 1U - begin < TILE ? last + 1U - begin : TILE);
    const bool bf16 = kn::tile_from_bf16(begin, last);
    const unsigned warp = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const std::size_t row0 = static_cast<std::size_t>(h) * d.max_positions + begin;

    float qf[G][PER];
#pragma unroll
    for (unsigned g = 0; g < G; ++g) {
        const float* qp = q + static_cast<std::size_t>(r) * qv.rs() + static_cast<std::size_t>(h * G + g) * qv.gs() + lane * PER;
#pragma unroll
        for (unsigned e = 0; e < PER; ++e) qf[g][e] = qp[e];
    }
    for (unsigned k = warp; k < n; k += WARPS) {
        float x[PER];
        if (bf16) load_bf16<PER>(kc + (row0 + k) * D + lane * PER, x);
        else load_shadow<PER, I4>(kb, lay, row0 + k, lane, x);
        float s[G];
#pragma unroll
        for (unsigned g = 0; g < G; ++g) {
            float a = 0.0f;
#pragma unroll
            for (unsigned e = 0; e < PER; ++e) a = __fmaf_rn(qf[g][e], x[e], a);
#pragma unroll
            for (unsigned o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffU, a, o);
            s[g] = a;
        }
        if (lane == 0)
#pragma unroll
            for (unsigned g = 0; g < G; ++g) prob[g * TILE + k] = s[g] * d.scale;
    }
    __syncthreads();
    float* part = partials + ((static_cast<std::size_t>(r) * d.kv_heads + h) * max_tiles + t) * (2U * G + G * D);
    if (warp < G) {
        float* p = prob + warp * TILE;
        float m = __int_as_float(0xff800000);
        for (unsigned i = lane; i < n; i += 32U) m = fmaxf(m, p[i]);
#pragma unroll
        for (unsigned o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, o));
        float l = 0.0f;
        for (unsigned i = lane; i < n; i += 32U) {
            const float e = cc_expf(p[i] - m);
            p[i] = e;
            l += e;
        }
#pragma unroll
        for (unsigned o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffU, l, o);
        if (lane == 0) part[warp] = m, part[G + warp] = l;
    }
    __syncthreads();
    float acc[G][PER];
#pragma unroll
    for (unsigned g = 0; g < G; ++g)
#pragma unroll
        for (unsigned e = 0; e < PER; ++e) acc[g][e] = 0.0f;
    for (unsigned k = warp; k < n; k += WARPS) {
        float x[PER];
        if (bf16) load_bf16<PER>(vc + (row0 + k) * D + lane * PER, x);
        else load_shadow<PER, I4>(vb, lay, row0 + k, lane, x);
#pragma unroll
        for (unsigned g = 0; g < G; ++g) {
            const float p = prob[g * TILE + k];
#pragma unroll
            for (unsigned e = 0; e < PER; ++e) acc[g][e] = __fmaf_rn(p, x[e], acc[g][e]);
        }
    }
    constexpr unsigned stride = G * D;
    if (warp >= 4) {
        float* dst = red + (warp - 4U) * stride;
#pragma unroll
        for (unsigned g = 0; g < G; ++g)
#pragma unroll
            for (unsigned e = 0; e < PER; ++e) dst[g * D + lane * PER + e] = acc[g][e];
    }
    __syncthreads();
    if (warp < 4) {
        const float* src = red + warp * stride;
#pragma unroll
        for (unsigned g = 0; g < G; ++g)
#pragma unroll
            for (unsigned e = 0; e < PER; ++e) acc[g][e] += src[g * D + lane * PER + e];
    }
    __syncthreads();
    if (warp >= 1 && warp < 4) {
        float* dst = red + (warp - 1U) * stride;
#pragma unroll
        for (unsigned g = 0; g < G; ++g)
#pragma unroll
            for (unsigned e = 0; e < PER; ++e) dst[g * D + lane * PER + e] = acc[g][e];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (unsigned w = 0; w < 3; ++w) {
            const float* src = red + w * stride;
#pragma unroll
            for (unsigned g = 0; g < G; ++g)
#pragma unroll
                for (unsigned e = 0; e < PER; ++e) acc[g][e] += src[g * D + lane * PER + e];
        }
#pragma unroll
        for (unsigned g = 0; g < G; ++g)
#pragma unroll
            for (unsigned e = 0; e < PER; ++e) part[2U * G + g * D + lane * PER + e] = acc[g][e];
    }
}

// Ordered merge of the tiles [0, last / TILE] of (row, query head); the sigmoid gate is applied to the merged value.
template <unsigned D>
__global__ void __launch_bounds__(D)
    combine_kernel(AttentionDims d, DecodeRows rp, const float* partials, std::uint32_t max_tiles, const float* gate, GroupedView gv, float* out) {
    const std::uint32_t r = blockIdx.x / d.heads, head = blockIdx.x % d.heads, G = d.heads / d.kv_heads;
    const std::uint32_t h = head / G, g = head % G, dim = threadIdx.x, width = 2U * G + G * D;
    const std::uint32_t nc = row_pos(rp, r) / TILE + 1U;
    const float* base = partials + (static_cast<std::size_t>(r) * d.kv_heads + h) * max_tiles * width;
    float mx = __int_as_float(0xff800000);
    for (std::uint32_t t = 0; t < nc; ++t) mx = fmaxf(mx, base[static_cast<std::size_t>(t) * width + g]);
    float num = 0.0f, den = 0.0f;
    for (std::uint32_t t = 0; t < nc; ++t) {
        const float* p = base + static_cast<std::size_t>(t) * width;
        const float w = cc_expf(p[g] - mx);
        den = __fmaf_rn(w, p[G + g], den);
        num = __fmaf_rn(w, p[2U * G + g * D + dim], num);
    }
    float v = num / den;
    if (gate != nullptr) v *= cc_sigmoid(gate[static_cast<std::size_t>(r) * gv.rs() + static_cast<std::size_t>(head) * gv.gs() + dim]);
    out[(static_cast<std::size_t>(r) * d.heads + head) * D + dim] = v;
}

[[nodiscard]] std::uint32_t max_tiles_of(const AttentionDims& d) { return (d.max_positions + TILE - 1U) / TILE; }
[[nodiscard]] bool geometry_ok(const AttentionDims& d) {
    const std::uint32_t g = d.kv_heads == 0U ? 0U : d.heads / d.kv_heads;
    return d.max_positions != 0U && d.kv_heads != 0U && d.heads == g * d.kv_heads && (d.head_dim == 128U || d.head_dim == 256U) &&
           (g == 2U || g == 4U || g == 6U || g == 8U);
}

template <unsigned D, unsigned G>
cudaError_t launch_split(const AttentionDims& d, const float* q, const GroupedView& qv, const std::uint16_t* kc, const std::uint16_t* vc,
                         const kv::PlaneLayout& lay, const KvShadowNvfp4& sh, const DecodeRows& rp, std::uint32_t rows, float* partials,
                         cudaStream_t stream) {
    if (sh.int4)
        split_kernel<D, G, true><<<dim3(max_tiles_of(d), d.kv_heads, rows), THREADS, 0, stream>>>(d, q, qv, kc, vc, lay, sh.k, sh.v, rp,
                                                                                                   partials, max_tiles_of(d));
    else
        split_kernel<D, G, false><<<dim3(max_tiles_of(d), d.kv_heads, rows), THREADS, 0, stream>>>(d, q, qv, kc, vc, lay, sh.k, sh.v, rp,
                                                                                                    partials, max_tiles_of(d));
    return cudaGetLastError();
}

template <unsigned D>
cudaError_t launch_for_group(std::uint32_t g, const AttentionDims& d, const float* q, const GroupedView& qv, const std::uint16_t* kc,
                             const std::uint16_t* vc, const kv::PlaneLayout& lay, const KvShadowNvfp4& sh, const DecodeRows& rp,
                             std::uint32_t rows, float* partials, cudaStream_t stream) {
    switch (g) {
        case 2: return launch_split<D, 2>(d, q, qv, kc, vc, lay, sh, rp, rows, partials, stream);
        case 4: return launch_split<D, 4>(d, q, qv, kc, vc, lay, sh, rp, rows, partials, stream);
        case 6: return launch_split<D, 6>(d, q, qv, kc, vc, lay, sh, rp, rows, partials, stream);
        case 8: return launch_split<D, 8>(d, q, qv, kc, vc, lay, sh, rp, rows, partials, stream);
        default: return cudaErrorNotSupported;
    }
}

}  // namespace

std::size_t kv_shadow_nvfp4_plane_bytes(const AttentionDims& d, bool int4) {
    const auto lay = geometry_ok(d) ? layout_of(d, int4) : std::nullopt;
    return lay ? lay->bytes : 0U;
}

cudaError_t kv_shadow_nvfp4(const AttentionDims& d, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowNvfp4& sh,
                            std::uint32_t pos_begin, std::uint32_t count, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    const auto lay = geometry_ok(d) ? layout_of(d, sh.int4) : std::nullopt;
    if (!lay || sh.k == nullptr || sh.v == nullptr || sh.failure == nullptr || pos_begin > d.max_positions || count > d.max_positions - pos_begin ||
        count > (INT32_MAX / 2U) / d.kv_heads)
        return cudaErrorInvalidValue;
    shadow_kernel<<<count * d.kv_heads * 2U, 32, 0, stream>>>(d, reinterpret_cast<const std::uint16_t*>(k_cache),
                                                              reinterpret_cast<const std::uint16_t*>(v_cache), *lay, sh.k, sh.v, sh.failure,
                                                              pos_begin, DecodeRows{nullptr, nullptr}, false, sh.int4, sh.rne);
    return cudaGetLastError();
}

cudaError_t kv_shadow_nvfp4_rows(const AttentionDims& d, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowNvfp4& sh,
                                 const std::uint32_t* pos0_dev, std::uint32_t rows, cudaStream_t stream, const RowMap& rm) {
    const auto lay = geometry_ok(d) ? layout_of(d, sh.int4) : std::nullopt;
    if (!lay || rows > kMaxRows || sh.k == nullptr || sh.v == nullptr || sh.failure == nullptr) return cudaErrorInvalidValue;
    if (rm.slot || rm.self) return cudaErrorNotSupported;
    if (rows == 0) return cudaSuccess;
    shadow_kernel<<<rows * d.kv_heads * 2U, 32, 0, stream>>>(d, reinterpret_cast<const std::uint16_t*>(k_cache),
                                                             reinterpret_cast<const std::uint16_t*>(v_cache), *lay, sh.k, sh.v, sh.failure, 0,
                                                             DecodeRows{pos0_dev, rm.pos}, true, sh.int4, sh.rne);
    return cudaGetLastError();
}

std::size_t attention_decode_nvfp4_scratch_floats(const AttentionDims& d, std::uint32_t rows) {
    if (!geometry_ok(d)) return 0U;
    const std::size_t g = d.heads / d.kv_heads;
    return static_cast<std::size_t>(rows) * d.kv_heads * max_tiles_of(d) * (2U * g + g * d.head_dim);
}

cudaError_t attention_decode_nvfp4(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                                   const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowNvfp4& sh,
                                   const std::uint32_t* pos0_dev, std::uint32_t rows, float* out, float* scratch, cudaStream_t stream,
                                   const RowMap& rm) {
    const auto lay = geometry_ok(d) ? layout_of(d, sh.int4) : std::nullopt;
    if (!lay || rows == 0 || rows > kMaxRows || sh.k == nullptr || sh.v == nullptr || scratch == nullptr) return cudaErrorInvalidValue;
    if (rm.slot || rm.self) return cudaErrorNotSupported;  // the shadow is indexed by position: no slot dimension, no leaf K/V index
    const DecodeRows rp{pos0_dev, rm.pos};
    const auto* kc = reinterpret_cast<const std::uint16_t*>(k_cache);
    const auto* vc = reinterpret_cast<const std::uint16_t*>(v_cache);
    const std::uint32_t g = d.heads / d.kv_heads;
    cudaError_t e = d.head_dim == 256U ? launch_for_group<256>(g, d, q, qv, kc, vc, *lay, sh, rp, rows, scratch, stream)
                                       : launch_for_group<128>(g, d, q, qv, kc, vc, *lay, sh, rp, rows, scratch, stream);
    if (e != cudaSuccess) return e;
    if (d.head_dim == 256U) combine_kernel<256><<<rows * d.heads, 256, 0, stream>>>(d, rp, scratch, max_tiles_of(d), gate, gv, out);
    else combine_kernel<128><<<rows * d.heads, 128, 0, stream>>>(d, rp, scratch, max_tiles_of(d), gate, gv, out);
    return cudaGetLastError();
}

}  // namespace strix::cuda_core

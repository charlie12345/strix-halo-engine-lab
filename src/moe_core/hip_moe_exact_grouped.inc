// Shared MoE core: the exact grouped routed-expert kernels (pair count, scan, fill, grouped projection, activation,
// merge). Textual fragment included inside the launcher's namespace; the including file provides ExactAddr,
// kExactOut / kExactPairs / kExactWaves, WeightKind and the load / store helpers. Model launchers only bind and launch.
template <template <class> class Addr>
__global__ void exact_grouped_count_kernel(Addr<const std::uint32_t> routes, Addr<const float> weights,
    std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts, std::uint32_t* counts, std::uint32_t* status) {
    const auto p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= rows * top_k) return;
    const auto r = p / top_k, s = p % top_k;
    const auto e = *routes.at(r, s);
    if (e >= experts || !isfinite(*weights.at(r, s))) { atomicOr(status, 1U); return; }
    atomicAdd(&counts[e], 1U);
}
// offsets[e] = sum of counts below e; cursor = copy of offsets for the fill. One wave32 (the launch is dim3(1) x
// dim3(32)): lane l owns the contiguous experts of moe_core::exact_grouped_scan_range; its local sum, an exclusive
// wave scan of the lane sums, then the lane's own prefix walk. Integer sums, so the offsets equal the serial walk's
// whatever the grouping. cursor may alias counts (window rows): every lane reads its counts in the first pass, the
// scan's shuffles order all those reads before any store, and the second pass reads each count before its own store.
__global__ void exact_grouped_scan_kernel(const std::uint32_t* counts, std::uint32_t experts, std::uint32_t* offsets,
    std::uint32_t* cursor) {
    if (blockIdx.x != 0U || threadIdx.x >= 32U) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x);
    const auto [first, last] = moe_core::exact_grouped_scan_range(experts, lane);
    std::uint32_t local = 0;
    for (auto e = first; e < last; ++e) local += counts[e];
    std::uint32_t inclusive = local;
#pragma unroll
    for (unsigned d = 1U; d < 32U; d *= 2U) {
        const auto up = static_cast<std::uint32_t>(__shfl_up(static_cast<int>(inclusive), d, 32));
        if (lane >= d) inclusive += up;
    }
    std::uint32_t sum = inclusive - local;
    for (auto e = first; e < last; ++e) { const auto n = counts[e]; offsets[e] = sum; cursor[e] = sum; sum += n; }
    if (lane == 31U) offsets[experts] = inclusive;
}
template <template <class> class Addr>
__global__ void exact_grouped_fill_kernel(Addr<const std::uint32_t> routes, std::uint32_t rows, std::uint32_t top_k,
    std::uint32_t* cursor, std::uint32_t* pairs, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= rows * top_k) return;
    const auto e = *routes.at(p / top_k, p % top_k);
    pairs[atomicAdd(&cursor[e], 1U)] = p;
}

// Input of pair p = (r, s): in.at(r, s) (routed rows: slot stride 0; intermediates: the pair's [gate | up] slot).
// Output: out.at(r, s) + out_offset + output index.
// Staged trait (moe_core::exact_grouped_strip_lds_bytes != 0, dynamic LDS = that many bytes): the block decodes its
// kExactOut x width strip once into LDS (FP32, [feature][output]) with the same load_weight<Kind> values, and every
// wave / pair tile reads it there instead of re-decoding it per tile. Operands and accumulation order are unchanged.
// Paired launch (separate gate and up of one kind and width): output strips [0, split) read `weights` (rows
// expert * split + o), strips [split, outputs) read `weights_hi` (rows expert * (outputs - split) + o - split); a single
// tensor passes split == outputs. The block only picks its tensor; every dot is the one of its own launch.
// Waves (moe_core::exact_grouped_block_waves): pair tiles of one expert per block sharing the strip; only which wave
// evaluates which tile changes.
template <typename Input, WeightKind Kind, bool Staged, std::uint32_t Waves>
__global__ __launch_bounds__(32U * Waves) void exact_batched_expert_projection_kernel(
    ExactAddr<const Input> input, std::uint32_t top_k,
    const void* weights_lo, const void* weights_hi, std::uint32_t split, std::uint32_t width, std::uint32_t outputs,
    const std::uint32_t* offsets, const std::uint32_t* pairs,
    ExactAddr<float> out, std::uint32_t out_offset, const std::uint32_t* status) {
    static_assert(kExactOut == 4U, "the staged strip holds one float4 per feature");
    extern __shared__ float4 exact_strip[];
    if (*status != 0U) return;
    const auto expert = static_cast<std::uint32_t>(blockIdx.y);
    const auto o0 = static_cast<std::uint32_t>(blockIdx.x) * kExactOut;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U, wave = static_cast<std::uint32_t>(threadIdx.x) / 32U;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    const bool hi = o0 >= split;
    const void* const weights = hi ? weights_hi : weights_lo;
    const auto row0 = static_cast<std::uint64_t>(expert) * (hi ? outputs - split : split) + (hi ? o0 - split : o0);
    if constexpr (Staged) {
        if (begin == end) return;   // block-uniform: no thread reaches the barrier
        for (auto f = static_cast<std::uint32_t>(threadIdx.x); f < width; f += 32U * Waves)
            exact_strip[f] = make_float4(load_weight<Kind>(weights, width, row0, f),
                load_weight<Kind>(weights, width, row0 + 1U, f), load_weight<Kind>(weights, width, row0 + 2U, f),
                load_weight<Kind>(weights, width, row0 + 3U, f));
        __syncthreads();
    }
    for (auto tile = begin + wave * kExactPairs; tile < end; tile += Waves * kExactPairs) {
        std::uint32_t pair[kExactPairs];
        const Input* in[kExactPairs];
#pragma unroll
        for (std::uint32_t q = 0; q < kExactPairs; ++q) {
            pair[q] = pairs[tile + q < end ? tile + q : tile];
            in[q] = input.at(pair[q] / top_k, pair[q] % top_k);
        }
        float acc[kExactOut][kExactPairs][8];
#pragma unroll
        for (std::uint32_t o = 0; o < kExactOut; ++o)
#pragma unroll
            for (std::uint32_t q = 0; q < kExactPairs; ++q)
#pragma unroll
                for (std::uint32_t j = 0; j < 8U; ++j) acc[o][q][j] = 0.0F;
        for (std::uint32_t i = 0; i < width; i += kThreads) {
#pragma unroll
            for (std::uint32_t j = 0; j < 8U; ++j) {
                const auto feature = i + 32U * j + lane;
                if (feature >= width) continue;
                float w[kExactOut];
                if constexpr (Staged) {
                    const float4 s = exact_strip[feature];
                    w[0] = s.x; w[1] = s.y; w[2] = s.z; w[3] = s.w;
                } else {
#pragma unroll
                    for (std::uint32_t o = 0; o < kExactOut; ++o) w[o] = load_weight<Kind>(weights, width, row0 + o, feature);
                }
#pragma unroll
                for (std::uint32_t q = 0; q < kExactPairs; ++q) {
                    const float a = load_expert_activation<Kind>(in[q], feature);
#pragma unroll
                    for (std::uint32_t o = 0; o < kExactOut; ++o) acc[o][q][j] += a * w[o];
                }
            }
        }
#pragma unroll
        for (std::uint32_t q = 0; q < kExactPairs; ++q)
#pragma unroll
            for (std::uint32_t o = 0; o < kExactOut; ++o) {
                float* v = acc[o][q];
                v[0] += v[4]; v[1] += v[5]; v[2] += v[6]; v[3] += v[7];
                v[0] += v[2]; v[1] += v[3];
                v[0] += v[1];
                float s = v[0];
                for (int st = 16; st > 0; st /= 2) s += __shfl_down(s, static_cast<unsigned>(st), 32);
                if (lane == 0U && tile + q < end) out.at(pair[q] / top_k, pair[q] % top_k)[out_offset + o0 + o] = s;
            }
    }
}

template <typename Storage>
__global__ void exact_grouped_merge_kernel(ExactAddr<const float> dots, ExactAddr<const float> route_weights,
    ExactAddr<Storage> outputs, std::uint32_t top_k, std::uint32_t hidden, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto o = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (o >= hidden) return;
    float acc = 0.0F;
    for (std::uint32_t s = 0; s < top_k; ++s)
        acc = acc + dots.at(r, s)[o] * *route_weights.at(r, s);
    store_activation(&outputs.at(r, 0U)[o], acc);
}

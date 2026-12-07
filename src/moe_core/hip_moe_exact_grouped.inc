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
// offsets[e] = sum of counts below e; cursor = copy of offsets for the fill.
__global__ void exact_grouped_scan_kernel(const std::uint32_t* counts, std::uint32_t experts, std::uint32_t* offsets,
    std::uint32_t* cursor) {
    if (threadIdx.x != 0U || blockIdx.x != 0U) return;
    std::uint32_t sum = 0;
    // cursor may alias counts (window rows): read each count before its cursor is written.
    for (std::uint32_t e = 0; e < experts; ++e) { const auto n = counts[e]; offsets[e] = sum; cursor[e] = sum; sum += n; }
    offsets[experts] = sum;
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
template <typename Input, WeightKind Kind, bool Staged>
__global__ __launch_bounds__(32U * kExactWaves) void exact_batched_expert_projection_kernel(
    ExactAddr<const Input> input, std::uint32_t top_k,
    const void* weights, std::uint32_t width, std::uint32_t outputs,
    const std::uint32_t* offsets, const std::uint32_t* pairs,
    ExactAddr<float> out, std::uint32_t out_offset, const std::uint32_t* status) {
    static_assert(kExactOut == 4U, "the staged strip holds one float4 per feature");
    extern __shared__ float4 exact_strip[];
    if (*status != 0U) return;
    const auto expert = static_cast<std::uint32_t>(blockIdx.y);
    const auto o0 = static_cast<std::uint32_t>(blockIdx.x) * kExactOut;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U, wave = static_cast<std::uint32_t>(threadIdx.x) / 32U;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    const auto row0 = static_cast<std::uint64_t>(expert) * outputs + o0;
    if constexpr (Staged) {
        if (begin == end) return;   // block-uniform: no thread reaches the barrier
        for (auto f = static_cast<std::uint32_t>(threadIdx.x); f < width; f += 32U * kExactWaves)
            exact_strip[f] = make_float4(load_weight<Kind>(weights, width, row0, f),
                load_weight<Kind>(weights, width, row0 + 1U, f), load_weight<Kind>(weights, width, row0 + 2U, f),
                load_weight<Kind>(weights, width, row0 + 3U, f));
        __syncthreads();
    }
    for (auto tile = begin + wave * kExactPairs; tile < end; tile += kExactWaves * kExactPairs) {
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

// The serial activation expression (routed_activation_element) on every (row, slot) [gate | up] slot.
template <template <class> class Addr>
__global__ void exact_grouped_activation_kernel(Addr<float> slots, std::uint32_t top_k, std::uint32_t intermediate_size,
    const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto index = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= intermediate_size) return;
    const auto p = static_cast<std::uint32_t>(blockIdx.y);
    routed_activation_element(slots.at(p / top_k, p % top_k), index, intermediate_size);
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

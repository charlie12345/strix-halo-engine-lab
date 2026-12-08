template <bool Combine, bool Recompute, class Geometry, bool DownI8 = false, bool NextInject = false,
    bool SharedCombine = false>
__global__ __launch_bounds__(32U * Geometry::streams) void qpf2k_inject_norm_kernel(Qpf2kInjectNormRows a) {
    constexpr unsigned H = Geometry::hidden, C = H / 256U;
    static_assert(H % 256U == 0U && Geometry::streams == kInjectNormStreams);
    static_assert(!NextInject || (DownI8 && !Recompute));
    static_assert(!SharedCombine || (Combine && Recompute));
    __shared__ __align__(16) uint4 combined_tile[SharedCombine ? H / 8U : 1U];
    __shared__ __align__(16) float normalized_tile[NextInject ? Geometry::streams * H : 1U];
    const unsigned row = blockIdx.x, s = threadIdx.x / 32U, t = threadIdx.x % 32U;
    const auto* hyper = qpf2k_row(a.hyper, a.hyper_stride, row) + s * H + 8U * t;
    const auto* hidden = qpf2k_row(a.hidden, a.hidden_stride, row) + 8U * t;
    auto* streams = qpf2k_row(a.streams, a.streams_stride, row) + s * H + 8U * t;
    auto* normalized = qpf2k_row(a.normalized, a.normalized_stride, row) + s * H + 8U * t;
    const float gate = qpf2k_row(a.gates, a.gates_stride, row)[s];
    uint4 h[C];
    if constexpr (Combine) {
        // In the LDS form wave 0 adds and rounds the row once, publishing the
        // same BF16 packets to the other waves and to the combined output.
        // An in-place combined output can replace either source exactly: the
        // owner of each packet loads both operands before writing that packet.
        const auto* routed = qpf2k_row(a.routed, a.routed_stride, row) + 8U * t;
        if (!SharedCombine || s == 0U) {
            auto* combined = qpf2k_row(a.combined, a.combined_stride, row) + 8U * t;
#pragma unroll
            for (unsigned c = 0; c < C; ++c) {
                const uint4 x = *reinterpret_cast<const uint4*>(hidden + 256U * c), q = *reinterpret_cast<const uint4*>(routed + 256U * c);
                const std::uint32_t xw[4] = {x.x, x.y, x.z, x.w}, qw[4] = {q.x, q.y, q.z, q.w};
                std::uint32_t o[4];
#pragma unroll
                for (unsigned w = 0; w < 4U; ++w)
                    o[w] = qpf2k_round_bf16(qpf2k_add(qpf2k_bf16(xw[w], 0U), qpf2k_bf16(qw[w], 0U))) |
                        (qpf2k_round_bf16(qpf2k_add(qpf2k_bf16(xw[w], 1U), qpf2k_bf16(qw[w], 1U))) << 16U);
                const auto packet = make_uint4(o[0], o[1], o[2], o[3]);
                if constexpr (SharedCombine) {
                    combined_tile[32U * c + t] = packet;
                    if (a.combined) *reinterpret_cast<uint4*>(combined + 256U * c) = packet;
                } else h[c] = packet;
            }
        }
        // A null combined row stays private to this epilogue (no store, no aliasing).
        if (SharedCombine || a.combined) __syncthreads();
        if constexpr (!SharedCombine) {
            // The other waves must finish their reads before an aliased store.
            if (a.combined && s == 0U) {
                auto* combined = qpf2k_row(a.combined, a.combined_stride, row) + 8U * t;
#pragma unroll
                for (unsigned c = 0; c < C; ++c) *reinterpret_cast<uint4*>(combined + 256U * c) = h[c];
            }
        }
    } else {
#pragma unroll
        for (unsigned c = 0; c < C; ++c) h[c] = *reinterpret_cast<const uint4*>(hidden + 256U * c);
    }
    uint4 stored[C];
    float sum[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) sum[j] = 0.0F;
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
        const uint4 x = *reinterpret_cast<const uint4*>(hyper + 256U * c);
        uint4 hidden_packet;
        if constexpr (SharedCombine) hidden_packet = combined_tile[32U * c + t];
        else hidden_packet = h[c];
        const std::uint32_t xw[4] = {x.x, x.y, x.z, x.w};
        const std::uint32_t hw[4] = {hidden_packet.x, hidden_packet.y, hidden_packet.z, hidden_packet.w};
        std::uint32_t o[4];
#pragma unroll
        for (unsigned w = 0; w < 4U; ++w) {
            const std::uint32_t lo = qpf2k_round_bf16(qpf2k_fmac(qpf2k_bf16(xw[w], 0U), gate, qpf2k_bf16(hw[w], 0U)));
            const std::uint32_t hi = qpf2k_round_bf16(qpf2k_fmac(qpf2k_bf16(xw[w], 1U), gate, qpf2k_bf16(hw[w], 1U)));
            o[w] = lo | (hi << 16U);
            const float vlo = qpf2k_bf16(o[w], 0U), vhi = qpf2k_bf16(o[w], 1U);
            sum[2U * w] = qpf2k_fmac(sum[2U * w], vlo, vlo);
            sum[2U * w + 1U] = qpf2k_fmac(sum[2U * w + 1U], vhi, vhi);
        }
        stored[c] = make_uint4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<uint4*>(streams + 256U * c) = stored[c];
        if constexpr (Recompute) {
            if (a.mirror) *reinterpret_cast<uint4*>(qpf2k_row(a.mirror, a.mirror_stride, row) + s * H + 8U * t + 256U * c) = stored[c];
        }
    }
    // r[v] = r[v + stride] + r[v] (the norm kernel's operand order), v = 8 t + j.
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        float v = sum[j];
        v = qpf2k_add(qpf2k_from_lane<16U>(v), v);
        v = qpf2k_add(qpf2k_from_lane<8U>(v), v);
        v = qpf2k_add(qpf2k_from_lane<4U>(v), v);
        v = qpf2k_add(qpf2k_from_lane<2U>(v), v);
        v = qpf2k_add(qpf2k_from_lane<1U>(v), v);
        sum[j] = v;
    }
#pragma unroll
    for (unsigned j = 0; j < 4U; ++j) sum[j] = qpf2k_add(sum[j + 4U], sum[j]);
#pragma unroll
    for (unsigned j = 0; j < 2U; ++j) sum[j] = qpf2k_add(sum[j + 2U], sum[j]);
    const float total = __shfl(qpf2k_add(sum[1], sum[0]), 0, 32);
    const float inverse = rsqrtf(total / static_cast<float>(a.hidden_size) + a.epsilon);
    if constexpr (Recompute) {
        if (t == 0U) a.recompute_inverse[std::uint64_t{Geometry::streams} * row + s] = inverse;
        return;
    }
    const float* weight = a.norm + s * H + 8U * t;
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
        const std::uint32_t w[4] = {stored[c].x, stored[c].y, stored[c].z, stored[c].w};
        const float4 w0 = *reinterpret_cast<const float4*>(weight + 256U * c), w1 = *reinterpret_cast<const float4*>(weight + 256U * c + 4U);
        const float nw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float n[8];
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) n[j] = qpf2k_mul(qpf2k_mul(inverse, qpf2k_bf16(w[j / 2U], j % 2U)), nw[j]);
        *reinterpret_cast<float4*>(normalized + 256U * c) = make_float4(n[0], n[1], n[2], n[3]);
        *reinterpret_cast<float4*>(normalized + 256U * c + 4U) = make_float4(n[4], n[5], n[6], n[7]);
        if constexpr (NextInject) {
            auto* next = normalized_tile + s * H + 8U * t + 256U * c;
            reinterpret_cast<float4*>(next)[0] = make_float4(n[0], n[1], n[2], n[3]);
            reinterpret_cast<float4*>(next)[1] = make_float4(n[4], n[5], n[6], n[7]);
        }
        if constexpr (DownI8) {
            const auto offset = (std::uint64_t{row} * Geometry::streams + s) * H + 256U * c + 8U * t;
            store_hc_down_i8_packet(n, a.down_codes + offset, a.down_deltas + offset / 32U, t);
        }
    }
    if constexpr (NextInject) {
        __syncthreads();
        const auto* weights = a.next_inject + s * Geometry::streams * H;
        const auto value = hcw_injection_chain<Geometry>(normalized_tile, weights, t & 7U);
        if (t == 0U) qpf2k_row(a.next_gates, a.next_gates_stride, row)[s] = value;
    }
}

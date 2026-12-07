#pragma once

// Included in the HIP GDN chunk namespace after the projection/prep definitions.

// scan: one CTA (8 waves) per value head; wave w owns value columns 16 w .. 16 w + 15 and holds S^T for them
// (8 tiles, 64 FP32 per lane). Each chunk's operands are staged once in LDS from registers loaded during the previous
// chunk; v is already conv'd in prep; z (row epilogues) is loaded late in the chunk. A wave is 32 consecutive threads.
template <GdnRecurrentStorage Storage, bool B16, class Epilogue = RawCore,
    strix::RecurrentStateType State = strix::RecurrentStateType::f32>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6))) void scan_kernel(GdnPrefillRows rows, std::uint32_t count,
    typename strix::attn_core::rstate::Codec<State>::Elem* state,
    std::uint32_t key_heads, Conv conv, Scratch in, Epilogue epilogue = {}) {
    using Codec = strix::attn_core::rstate::Codec<State>;
    __shared__ __attribute__((aligned(16))) unsigned char qk_raw[2U * kC * kSQ * 2U];  // Qs | Ks, then O (FP32)
    __shared__ __attribute__((aligned(16))) _Float16 KTs[kD * kST];
    __shared__ __attribute__((aligned(16))) _Float16 Ts[kC * kST];
    __shared__ __attribute__((aligned(16))) _Float16 Ps[kC * kST];
    __shared__ __attribute__((aligned(16))) std::uint16_t Vs[kC * kSQ];
    __shared__ float2 Gs[kC];
    static_assert(kC * kSQ * 4U <= sizeof(qk_raw), "O alias");
    auto* Qs = reinterpret_cast<_Float16*>(qk_raw);
    auto* Ks = Qs + kC * kSQ;
    auto* Os = reinterpret_cast<float*>(qk_raw);
    const unsigned head = blockIdx.x, tid = threadIdx.x, lane = tid % 32U, w = tid / 32U, l16 = lane % 16U, rh = lane / 16U;
    if constexpr (requires { epilogue.commit_history(rows, count, head, key_heads, tid); })
        epilogue.commit_history(rows, count, head, key_heads, tid);
    const unsigned col = 16U * w + l16;
    // Row policy of the epilogue: with kWaveRows the wave's row index is a scalar, so z and epilogue rows w + 8 i get
    // scalar address bases (core/wave_uniform.hpp) and no per-lane row pointers stay live across the chunk loop beside
    // the 64-register state.
    const unsigned wrow = kEpilogueWaveRows<Epilogue> ? strix::core::wave_index(tid) : w;
    const std::uint32_t n = (count + kC - 1U) / kC;
    const std::uint64_t rows_p = static_cast<std::uint64_t>(n) * kC, kh = head % key_heads;
    const _Float16* q16 = in.q16 + kh * rows_p * kD;
    const _Float16* k16 = in.k16 + kh * rows_p * kD;
    const std::uint16_t* v16 = in.v16 + static_cast<std::uint64_t>(head) * rows_p * kD;
    float wn[4];
    epilogue.weights(lane, wn);

    u32x2 pq[4], pk[4];
    u32x4 ptp;
    float2 pg;
    u32x4 pv[2];      // v rows (BF16 bits)
    float zr[4][4];   // z of rows w + 8 i, channels p * 32 + lane (loaded late in the chunk)
    const auto prefetch = [&](std::uint32_t c) {
        const std::uint64_t r0 = static_cast<std::uint64_t>(c) * kC;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned idx = tid + 256U * j, r = idx / 32U, i = (idx % 32U) * 4U;
            pq[j] = *reinterpret_cast<const u32x2*>(q16 + (r0 + r) * kD + i);
            pk[j] = *reinterpret_cast<const u32x2*>(k16 + (r0 + r) * kD + i);
        }
        ptp = *reinterpret_cast<const u32x4*>(in.tp16 + ((static_cast<std::uint64_t>(head) * n + c) * 2U + tid / 128U) * kC * kC +
            (tid % 128U) * 8U);
        pg = in.ef[(static_cast<std::uint64_t>(head) * n + c) * kC + tid % kC];
#pragma unroll
        for (unsigned j = 0; j < 2U; ++j) {
            const unsigned idx = tid + 256U * j, r = idx / 16U, i = (idx % 16U) * 8U;
            pv[j] = *reinterpret_cast<const u32x4*>(v16 + (r0 + r) * kD + i);
        }
    };
    const auto prefetch_z = [&](std::uint32_t c) {
        if constexpr (Epilogue::kRows) {
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                const std::uint32_t row = c * kC + wrow + 8U * i, t = row < count ? row : count - 1U;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) zr[i][p] = in_z<B16>(rows, conv, t, static_cast<std::uint64_t>(head) * kD + 32U * p + lane);
            }
        }
    };
    // Incoming state: S^T tile kt, element e = S[col][16 kt + 2 e + rh].
    f32x8 st[8];
#pragma unroll
    for (unsigned kt = 0; kt < 8U; ++kt)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e)
            st[kt][e] = Codec::load(state[gwin::state_index<Storage>(head, 16U * kt + 2U * e + rh, col, kD)]);
    prefetch(0U);
    for (std::uint32_t c = 0; c < n; ++c) {
        const std::uint32_t first = c * kC, m = min(kC, count - first);
        // Stage the chunk.
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned idx = tid + 256U * j, r = idx / 32U, i = (idx % 32U) * 4U;
            *reinterpret_cast<u32x2*>(Qs + r * kSQ + i) = pq[j];
            *reinterpret_cast<u32x2*>(Ks + r * kSQ + i) = pk[j];
            _Float16 k4[4];
            __builtin_memcpy(k4, &pk[j], sizeof(k4));
#pragma unroll
            for (unsigned q = 0; q < 4U; ++q) KTs[(i + q) * kST + r] = k4[q];
        }
        {
            const unsigned x = tid % 128U, r = x / 4U, c8 = (x % 4U) * 8U;
            *reinterpret_cast<u32x4*>((tid < 128U ? Ts : Ps) + r * kST + c8) = ptp;
        }
        if (tid < kC) Gs[tid] = pg;
#pragma unroll
        for (unsigned j = 0; j < 2U; ++j) {
            const unsigned idx = tid + 256U * j, r = idx / 16U, i = (idx % 16U) * 8U;
            *reinterpret_cast<u32x4*>(Vs + r * kSQ + i) = pv[j];
        }
        __syncthreads();
        // Next chunk's operands (clamped: an unconditional issue keeps the loads in flight across the compute).
        prefetch(min(c + 1U, n - 1U));

        // KS = W(K16, X16^T), QS = W(Q16, X16^T).
        f32x8 ks[2] = {}, qs[2] = {};
#pragma unroll
        for (unsigned kt = 0; kt < 8U; ++kt) {
            const h16x16 xb = acc_frag(st[kt]);
#pragma unroll
            for (unsigned rt = 0; rt < 2U; ++rt) {
                ks[rt] = wmma(frag(Ks + (16U * rt + l16) * kSQ + 16U * kt), xb, ks[rt]);
                qs[rt] = wmma(frag(Qs + (16U * rt + l16) * kSQ + 16U * kt), xb, qs[rt]);
            }
            __builtin_amdgcn_sched_barrier(0);   // keeps each panel's fragment loads next to their use
        }
        // Y = v - e KS; U = W(T', Y); U16, U2_16 = fp16(U f).
        h16x16 yb[2], ub[2], ub2[2];
#pragma unroll
        for (unsigned rt = 0; rt < 2U; ++rt) {
            f32x8 y;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = 16U * rt + 2U * e + rh;
                y[e] = fmaf(-Gs[r].x, ks[rt][e], bf16_to_float(Vs[r * kSQ + col]));
            }
            yb[rt] = acc_frag(y);
        }
#pragma unroll
        for (unsigned rt = 0; rt < 2U; ++rt) {
            f32x8 u = {};
#pragma unroll
            for (unsigned s = 0; s <= rt; ++s) u = wmma(frag(Ts + (16U * rt + l16) * kST + 16U * s), yb[s], u);
            ub[rt] = acc_frag(u);
            f32x8 u2;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) u2[e] = u[e] * Gs[16U * rt + 2U * e + rh].y;
            ub2[rt] = acc_frag(u2);
        }
        __builtin_amdgcn_sched_barrier(0);
        prefetch_z(c);   // the epilogue's z: in flight across the state update and O
        __builtin_amdgcn_sched_barrier(0);
        // S^T <- W(K16^T, U2_16, seed eL S^T).
        const float el = Gs[kC - 1U].x;
#pragma unroll
        for (unsigned kt = 0; kt < 8U; ++kt) {
            f32x8 acc;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) acc[e] = st[kt][e] * el;
#pragma unroll
            for (unsigned s = 0; s < 2U; ++s) acc = wmma(frag(KTs + (16U * kt + l16) * kST + 16U * s), ub2[s], acc);
            if constexpr (State != strix::RecurrentStateType::f32) {
                // Every complete block has the same rounding boundary as an aligned call split. Branch-free: the
                // store round trip is idempotent (store(load(store(x))) == store(x), NaN included), so rounding the
                // final block here too leaves the stored bits unchanged and keeps the update loop one basic block.
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) acc[e] = strix::attn_core::rstate::stored_value<State>(acc[e]);
            }
            st[kt] = acc;
        }
        // O = W(P16, U16, seed e QS).
        if constexpr (Epilogue::kRows) __syncthreads();   // every wave is done with Qs / Ks (O aliases them)
#pragma unroll
        for (unsigned rt = 0; rt < 2U; ++rt) {
            f32x8 o;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) o[e] = qs[rt][e] * Gs[16U * rt + 2U * e + rh].x;
#pragma unroll
            for (unsigned s = 0; s <= rt; ++s) o = wmma(frag(Ps + (16U * rt + l16) * kST + 16U * s), ub[s], o);
            if constexpr (Epilogue::kRows) {
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) Os[(16U * rt + 2U * e + rh) * kSQ + col] = o[e];
            } else {
                float* core = rows.core + static_cast<std::uint64_t>(first) * rows.stride + head * kD + col;
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) {
                    const unsigned r = 16U * rt + 2U * e + rh;
                    if (r < m) core[static_cast<std::uint64_t>(r) * rows.stride] = o[e];
                }
            }
        }
        if constexpr (Epilogue::kRows) {
            __syncthreads();
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                const unsigned r = wrow + 8U * i;
                if (r < m) {
                    const float value[4] = {Os[r * kSQ + lane], Os[r * kSQ + 32U + lane], Os[r * kSQ + 64U + lane], Os[r * kSQ + 96U + lane]};
                    epilogue(first + r, head, value, zr[i], wn);
                }
            }
        }
        __syncthreads();   // the next stage overwrites every LDS buffer
    }
    // The store rebuilds its element addresses from a base pinned after the loop. Otherwise LLVM reuses the 64
    // per-element 64-bit addresses of the incoming-state load, live across the whole chunk loop beside the 64-register
    // state (128 VGPRs): for 16-bit state elements they spilled to scratch (allin56 g31: 436-476 B, 108-118 spills).
    // store_select == Codec::store without a per-element NaN branch next to the loop-carried tile.
    auto* out = state;
    asm volatile("" : "+s"(out));
#pragma unroll
    for (unsigned kt = 0; kt < 8U; ++kt)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e)
            out[gwin::state_index<Storage>(head, 16U * kt + 2U * e + rh, col, kD)] =
                strix::attn_core::rstate::store_select<State>(st[kt][e]);
}

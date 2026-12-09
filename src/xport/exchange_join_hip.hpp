#pragma once
// Exchange joins in a wire format (xport/exchange_format.hpp), HIP backend core: the kernels and launchers a binding
// uses when its own producer / consumer is not fused yet, and the reference for those that are.
//
//   pack:  FP32 device rows -> the next TX slot in the format; the kernel's last block publishes the message.
//   join:  out = [base +] (widen(rank 0) + widen(rank 1)), rank 0 first on both ranks (hip::load_peer_sum), with the
//          consumer's in-kernel RX wait. Reads a split-producer chunk frame as its two segments. When the progress
//          thread folded the exchange (Channel::fold_next) the same kernel reads the one folded FP32 slot instead.
//
// f32 moves and sums the FP32 words unchanged (EXACT). The packed formats change bits and belong to FAST / TURBO; both
// ranks still hold identical sums in every format. Bound through xport::Channel (decode: send_packed / join_packed
// below) and through HipBulkChannel views (prefill: enqueue_peer_sum on View::local / View::peer).
// Home: shared (backend core, HIP).
#include <hip/hip_runtime.h>
#include "channel_device.hpp"
#include "exchange_format_hip.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::xport::hip {

inline constexpr unsigned kJoinThreads = 256;
inline constexpr unsigned kJoinMaxBlocks = 512;
static_assert(kJoinThreads % dist::block_partials::kPackets == 0);  // a scale group never straddles two blocks

struct PackArgs {
    void* wire = nullptr;          // one wire segment (the TX slot)
    const float* source = nullptr; // elems FP32 values, the element order of the message
    std::size_t elems = 0;
    unsigned* invalid = nullptr;   // optional: counts lanes that held a value the format cannot carry
    ProducerTarget target{};       // on(): the last block publishes the message
};

template<ExchangeFormat Format>
__global__ __launch_bounds__(kJoinThreads) void exchange_pack_kernel(PackArgs a) {
    constexpr unsigned bits = exchange_block_bits(Format);
    const std::size_t packets = bits != 0 ? dist::block_partials::blocks(a.elems) * dist::block_partials::kPackets
                                          : a.elems / kExchangePacket;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kJoinThreads;
    bool invalid = false;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * kJoinThreads + threadIdx.x; p < packets; p += stride) {
        float values[kExchangePacket];
#pragma unroll
        for (unsigned i = 0; i < kExchangePacket; ++i) {
            const std::size_t e = p * kExchangePacket + i;
            values[i] = e < a.elems ? a.source[e] : 0.0F;  // padding of the last scale group
        }
        invalid |= ProducerPackWriter<Format>::store(a.wire, p, values);
    }
    if (invalid && a.invalid != nullptr) __hip_atomic_fetch_add(a.invalid, 1U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (a.target.on()) publish(a.target, gridDim.x);
}

struct PeerSumArgs {
    const void* rank0 = nullptr;   // wire payload of rank 0, or the folded FP32 slot when rank1 == nullptr
    const void* rank1 = nullptr;
    float* out = nullptr;          // elems FP32 values in the element order of the wire
    const float* base = nullptr;   // optional: out = base + sum (may alias out)
    std::size_t elems = 0;
    std::size_t head_elems = 0;    // split-producer chunk frame: values of the head segment (whole scale groups); 0 = one
    std::size_t head_bytes = 0;    // and its wire bytes
    RxView view{};
    bool wait = false;             // every block waits for the RX flag of `view` before it reads a payload
};

template<ExchangeFormat Format>
__global__ __launch_bounds__(kJoinThreads) void exchange_peer_sum_kernel(PeerSumArgs a) {
    if (a.wait) wait_view(a.view);
    const std::size_t packets = (a.elems + kExchangePacket - 1U) / kExchangePacket, head = a.head_elems / kExchangePacket;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kJoinThreads;
    const void* tail0 = static_cast<const std::byte*>(a.rank0) + a.head_bytes;
    const void* tail1 = a.rank1 != nullptr ? static_cast<const std::byte*>(a.rank1) + a.head_bytes : nullptr;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * kJoinThreads + threadIdx.x; p < packets; p += stride) {
        float sum[kExchangePacket];
        const bool in_head = p < head;
        const std::size_t at = in_head ? p : p - head;
        if (a.rank1 == nullptr) widen_packet<Format>(in_head ? a.rank0 : tail0, at, sum);
        else load_peer_sum<Format>(in_head ? a.rank0 : tail0, in_head ? a.rank1 : tail1, at, sum);
#pragma unroll
        for (unsigned i = 0; i < kExchangePacket; ++i) {
            const std::size_t e = p * kExchangePacket + i;
            if (e < a.elems) a.out[e] = a.base != nullptr ? rank_order_sum(a.base[e], sum[i]) : sum[i];
        }
    }
}

[[nodiscard]] inline unsigned join_blocks(std::size_t packets) {
    return static_cast<unsigned>(std::clamp<std::size_t>((packets + kJoinThreads - 1U) / kJoinThreads, 1U, kJoinMaxBlocks));
}

// The 16-bit and FP32 kernels move whole packets: their messages are multiples of four values.
[[nodiscard]] constexpr bool exchange_elems_admitted(ExchangeFormat f, std::size_t elems) noexcept {
    return elems != 0 && (exchange_block_bits(f) != 0 || elems % kExchangePacket == 0);
}

inline hipError_t enqueue_pack(ExchangeFormat f, hipStream_t stream, const PackArgs& a) {
    if (!exchange_elems_admitted(f, a.elems)) throw std::invalid_argument("xport exchange pack: element count outside the format");
    const std::size_t packets = exchange_block_bits(f) != 0
        ? dist::block_partials::blocks(a.elems) * dist::block_partials::kPackets : a.elems / kExchangePacket;
    const dim3 grid(join_blocks(packets)), block(kJoinThreads);
    using F = ExchangeFormat;
    switch (f) {
    case F::f32: hipLaunchKernelGGL((exchange_pack_kernel<F::f32>), grid, block, 0, stream, a); break;
    case F::f16: hipLaunchKernelGGL((exchange_pack_kernel<F::f16>), grid, block, 0, stream, a); break;
    case F::bf16: hipLaunchKernelGGL((exchange_pack_kernel<F::bf16>), grid, block, 0, stream, a); break;
    case F::i8b64: hipLaunchKernelGGL((exchange_pack_kernel<F::i8b64>), grid, block, 0, stream, a); break;
    case F::i6b64: hipLaunchKernelGGL((exchange_pack_kernel<F::i6b64>), grid, block, 0, stream, a); break;
    case F::i4b64: hipLaunchKernelGGL((exchange_pack_kernel<F::i4b64>), grid, block, 0, stream, a); break;
    }
    return hipGetLastError();
}

inline hipError_t enqueue_peer_sum(ExchangeFormat f, hipStream_t stream, const PeerSumArgs& a) {
    if (!exchange_elems_admitted(f, a.elems) || a.head_elems >= a.elems ||
        a.head_elems % dist::block_partials::kValues != 0 || a.head_bytes != exchange_segment_bytes(f, a.head_elems))
        throw std::invalid_argument("xport exchange join: element counts outside the format");
    const dim3 grid(join_blocks((a.elems + kExchangePacket - 1U) / kExchangePacket)), block(kJoinThreads);
    using F = ExchangeFormat;
    switch (f) {
    case F::f32: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::f32>), grid, block, 0, stream, a); break;
    case F::f16: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::f16>), grid, block, 0, stream, a); break;
    case F::bf16: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::bf16>), grid, block, 0, stream, a); break;
    case F::i8b64: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::i8b64>), grid, block, 0, stream, a); break;
    case F::i6b64: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::i6b64>), grid, block, 0, stream, a); break;
    case F::i4b64: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::i4b64>), grid, block, 0, stream, a); break;
    }
    return hipGetLastError();
}

// ---- xport::Channel (decode) ----

// Packs `elems` FP32 values of device memory `local` into the channel's next TX slot (one kernel; its last block
// publishes) and sends the message. `invalid`: optional device counter of values the format cannot carry.
template<class ChannelType, class Tag>
void send_packed(ChannelType& x, ExchangeFormat f, const float* local, std::size_t elems, const Tag& tag, unsigned* invalid = nullptr) {
    const std::size_t bytes = exchange_payload_bytes(f, 1, elems);
    void* wire = x.tx();
    if (enqueue_pack(f, x.options().stream, PackArgs{wire, local, elems, invalid, x.producer_target()}) != hipSuccess)
        throw std::runtime_error("xport exchange pack: kernel launch failed");
    x.send(bytes, tag, Publish::producer);
}

// The join of the oldest exchange not yet received: out = [base +] (rank 0 + rank 1), waited for in the kernel.
// `head_elems`: the values of the head part when the message was sent as a split-producer chunk frame.
template<class ChannelType>
void join_packed(ChannelType& x, ExchangeFormat f, float* out, const float* base, std::size_t elems, std::size_t head_elems = 0) {
    const RxView view = x.recv_view();
    PeerSumArgs a;
    a.out = out;
    a.base = base;
    a.elems = elems;
    a.view = view;
    a.wait = true;
    if (const void* folded = x.last_folded(); folded != nullptr) {
        a.rank0 = folded;  // already rank 0 + rank 1 in FP32, in the element order of the wire
        f = ExchangeFormat::f32;
    } else {
        const PeerOrder<const void*> order = peer_order<const void*>(x.last_local(), view.payload, x.options().rank);
        a.rank0 = order.rank0;
        a.rank1 = order.rank1;
        a.head_elems = head_elems;
        a.head_bytes = exchange_segment_bytes(f, head_elems);
    }
    if (enqueue_peer_sum(f, x.options().stream, a) != hipSuccess)
        throw std::runtime_error("xport exchange join: kernel launch failed");
}

// ---- HipBulkChannel (prefill): the join of one received View ----
inline void join_packed_view(ExchangeFormat f, hipStream_t stream, const void* local, const void* peer, unsigned rank,
                             float* out, const float* base, std::size_t elems) {
    const PeerOrder<const void*> order = peer_order(local, peer, rank);
    PeerSumArgs a;
    a.rank0 = order.rank0;
    a.rank1 = order.rank1;
    a.out = out;
    a.base = base;
    a.elems = elems;
    if (enqueue_peer_sum(f, stream, a) != hipSuccess) throw std::runtime_error("xport exchange join: kernel launch failed");
}

}  // namespace strix::xport::hip

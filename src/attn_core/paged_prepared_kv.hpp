#pragma once

#include "attn_core/kv_pack_head.hpp"
#include "attn_core/paged_kv_policy.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/kv_grouped_rows.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda/atomic>
#endif

namespace strix::attn_core::paged_kv {
namespace rows = attn::kv_grouped_rows;

struct Append {
    rows::Pages pages;
    const float* keys;
    const float* values;
    unsigned first;
    unsigned count;
    unsigned heads;
    unsigned dim;
    unsigned slots;
    bool wrapped;
    unsigned* failure;
};

struct AppendRows {
    rows::Pages pages;
    unsigned first;
    const std::uint32_t* device_position;
    unsigned first_row;
    unsigned count;

    __device__ rows::Lane operator[](unsigned index) const {
        return {pages, (device_position ? *device_position : first) + index};
    }
};

inline constexpr unsigned kBf16Block = 128U;

// Match the linear BF16 writer's geometry and finite check. A work-group writes
// one whole row of one plane and resolves its destination once.
template <class Lanes>
__global__ __launch_bounds__(kBf16Block) void store_bf16(Append a, Lanes lanes, unsigned first_row) {
    const unsigned index = blockIdx.x;
    if constexpr (requires { lanes.writes(index); }) {
        if (!lanes.writes(index)) return;
    }
    const auto lane = lanes[index];
    const unsigned width = a.heads * a.dim;
    const bool value = blockIdx.y != 0U;
    const auto* src = (value ? a.values : a.keys) + (std::size_t{first_row} + index) * width;
    auto* dst = reinterpret_cast<std::uint16_t*>(
        lane.write(a.wrapped ? a.slots : 0U, value, std::size_t{width} * sizeof(std::uint16_t)));
    namespace cr = attn::cache_rows;
    bool finite = true;
    for (unsigned col = threadIdx.x; col < width; col += kBf16Block) {
        const float x = src[col];
        const auto bits = cr::encode(x);
        finite = finite && cr::finite(x) && cr::finite(bits);
        dst[col] = bits;
    }
    if (!finite) atomicOr(a.failure, 1U);
}

enum class StorePass { validate, write, fused };

template <kv::Form Form>
inline constexpr bool can_fuse = Form == kv::Form::int8_token || Form == kv::Form::int4_g16 ||
                                 Form == kv::Form::nvfp4_g16_paged;

struct Bf16Source {
    const float* data;
    __device__ std::uint16_t operator[](unsigned i) const {
        return weight::scalar_float::bf16_encode(data[i]);
    }
};

// Other heads can flag a rejected append while this block is running. Read
// the flag atomically and keep all 32 packer lanes on the same path.
__device__ __forceinline__ bool failed_append(unsigned* failure) {
    unsigned status = 0U;
#if defined(__HIPCC__)
    if (threadIdx.x == 0U) status = __hip_atomic_load(failure, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, status)) != 0;
#else
    if (threadIdx.x == 0U) {
        ::cuda::atomic_ref<unsigned, ::cuda::thread_scope_device> flag(*failure);
        status = flag.load(::cuda::memory_order_relaxed);
    }
    return __shfl_sync(0xffffffffU, status, 0) != 0U;
#endif
}

#if defined(__HIPCC__)
// Wave32, 128 columns: keep the rounded source live across the head maximum
// and emit four adjacent codes per lane. Use the same FP32 scale and quotient
// as the generic writer, including halfway cases.
__device__ __forceinline__ void store_int8_head128(Bf16Source source, std::uint8_t* codes,
                                                  std::uint8_t* scales, unsigned* failure) {
    namespace codec = kv_pack::codec;
    namespace i8 = attn::kv_int8_token;
    const unsigned lane = threadIdx.x;
    std::uint16_t bits[4];
    unsigned maximum = 0U;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        bits[i] = source[4U * lane + i];
        maximum = max(maximum, codec::magnitude(bits[i]));
    }
    maximum = kv_pack::warp_max(maximum);
    if (!codec::finite(maximum)) {
        if (lane == 0U) atomicOr(failure, 1U);
        return;
    }
    const float scale = i8::scale(codec::sf::u2f(maximum << 16U));
    if (lane == 0U) *reinterpret_cast<float*>(scales) = scale;
    std::uint32_t packet = 0U;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        const float x = codec::sf::u2f(unsigned{bits[i]} << 16U);
        const auto code = static_cast<std::int8_t>(i8::code(x, scale));
        packet |= std::uint32_t{static_cast<std::uint8_t>(code)} << (8U * i);
    }
    reinterpret_cast<std::uint32_t*>(codes)[lane] = packet;
}
#endif

template <kv::Form Form, StorePass Pass, class Lanes>
__global__ void store_lanes(Append a, Lanes block) {
    if constexpr (requires { block.writes(blockIdx.y); }) {
        if (!block.writes(blockIdx.y)) return;
    }
    const unsigned input_row = block.first_row + blockIdx.y;
    const unsigned head = blockIdx.x;
    const bool value = blockIdx.z != 0U;
    const auto offset = (std::size_t{input_row} * a.heads + head) * a.dim;
    const Bf16Source source{(value ? a.values : a.keys) + offset};
    if constexpr (Pass == StorePass::validate) {
        kv_pack::pack_head<Form, false>(source, a.dim, nullptr, nullptr, nullptr, a.failure);
    } else {
        if constexpr (Pass == StorePass::fused) {
            static_assert(can_fuse<Form>);
            if (failed_append(a.failure)) return;
            if constexpr (Form != kv::Form::int8_token) {
                namespace codec = kv_pack::codec;
                namespace cs = attn::cache_shadow;
                const auto maximum = kv_pack::head_max(source, a.dim);
                bool valid = codec::finite(maximum);
                if constexpr (Form == kv::Form::int4_g16) {
                    // The largest group maximum bounds every group's FP16 scale.
                    valid = valid && !cs::half_special(cs::Int4G16::scale_bits(codec::sf::u2f(maximum << 16U)));
                }
                if (!valid) {
                    if (threadIdx.x == 0U) atomicOr(a.failure, 1U);
                    return;
                }
            }
        } else {
            if (*a.failure != 0U) return;
        }
        const rows::Row<Form> layout{a.heads, a.dim};
        auto* row = block[blockIdx.y].write(a.wrapped ? a.slots : 0U, value, layout.bytes());
#if defined(__HIPCC__)
        if constexpr (Form == kv::Form::int8_token && Pass == StorePass::fused) {
            if (a.dim == 128U) {
                store_int8_head128(source, layout.codes(row, head), layout.scales(row, head), a.failure);
                return;
            }
        }
#endif
        kv_pack::pack_head<Form, true>(source, a.dim, layout.codes(row, head), layout.scales(row, head),
                                      layout.outer(row, head), a.failure);
    }
}

inline bool valid(Append a) {
    return a.pages && a.keys && a.values && a.failure && a.count != 0U && a.count <= 65535U &&
           a.heads != 0U && a.dim != 0U && a.dim <= 256U && a.dim % 32U == 0U &&
           a.heads <= UINT32_MAX / a.dim && a.first <= UINT32_MAX - a.count &&
           (a.wrapped ? a.slots >= a.count : a.slots >= a.first + a.count);
}

#if defined(__HIPCC__)
using Stream = hipStream_t;
using Error = hipError_t;
inline constexpr auto success = hipSuccess;
inline constexpr auto invalid = hipErrorInvalidValue;
inline auto last_error() { return hipGetLastError(); }
#else
using Stream = cudaStream_t;
using Error = cudaError_t;
inline constexpr auto success = cudaSuccess;
inline constexpr auto invalid = cudaErrorInvalidValue;
inline auto last_error() { return cudaGetLastError(); }
#endif

template <class Lanes>
Error enqueue_bf16(Append a, Lanes lanes, unsigned first_row, unsigned count, Stream stream) {
    store_bf16<<<dim3(count, 2U), kBf16Block, 0U, stream>>>(a, lanes, first_row);
    return last_error();
}

template <kv::Form Form, class Lanes>
Error enqueue_lanes(Append a, const Lanes& block, Stream stream);

template <kv::Form Form>
Error enqueue(Append a, Stream stream, const std::uint32_t* device_position = nullptr) {
    if (!valid(a) || (device_position && a.count != 1U)) return invalid;
    return enqueue_lanes<Form>(a, AppendRows{a.pages, a.first, device_position, 0U, a.count}, stream);
}

// The append owns writable rows. The caller must discard or restore them
// on failure, even if a different head or lane has already written its bytes.
template <kv::Form Form, class Lanes>
Error enqueue_quantized(Append a, const Lanes& block, Stream stream, bool fused) {
    const dim3 grid(a.heads, block.count, 2U);
    if constexpr (can_fuse<Form>) {
        if (fused) {
            store_lanes<Form, StorePass::fused><<<grid, 32U, 0U, stream>>>(a, block);
            const auto status = last_error();
#if defined(__HIPCC__)
            if constexpr (Form == kv::Form::int8_token)
                if (status == success) note_hip_int8_store<Int8Store::fused_append>();
#endif
            return status;
        }
    }
    store_lanes<Form, StorePass::validate><<<grid, 32U, 0U, stream>>>(a, block);
    if (const auto status = last_error(); status != success) return status;
    store_lanes<Form, StorePass::write><<<grid, 32U, 0U, stream>>>(a, block);
    const auto status = last_error();
#if defined(__HIPCC__)
    if constexpr (Form == kv::Form::int8_token)
        if (status == success) note_hip_int8_store<Int8Store::validate_write>();
#endif
    return status;
}

template <kv::Form Form, class Lanes>
Error enqueue_lanes(Append a, const Lanes& block, Stream stream) {
    if constexpr (Form == kv::Form::nvfp4_g16_paged)
        if (a.dim == 0U || a.dim % kv::nvfp4_paged_head_alignment != 0U) return invalid;
    if constexpr (Form == kv::Form::bf16) {
        return enqueue_bf16(a, block, block.first_row, block.count, stream);
    } else {
        return enqueue_quantized<Form>(a, block, stream, fused_store_enabled());
    }
}

}  // namespace strix::attn_core::paged_kv

#pragma once

#include "attn_core/kv_pack_head.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/kv_grouped_rows.hpp"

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

template <kv::Form Form, bool Write>
__device__ void store_row(Append a, unsigned input_row, rows::Lane lane) {
    if constexpr (Write) {
        if (*a.failure != 0U) return;
    }
    const rows::Row<Form> layout{a.heads, a.dim};
    const bool value = blockIdx.z != 0U;
    const std::size_t offset = (std::size_t{input_row} * a.heads + blockIdx.x) * a.dim;
    struct Bf16Source {
        const float* data;
        __device__ std::uint16_t operator[](unsigned i) const {
            return weight::scalar_float::bf16_encode(data[i]);
        }
    };
    auto* row = lane.write(a.wrapped ? a.slots : 0U, value, layout.bytes());
    kv_pack::pack_head<Form, Write>(Bf16Source{(value ? a.values : a.keys) + offset}, a.dim,
                                    layout.codes(row, blockIdx.x), layout.scales(row, blockIdx.x),
                                    layout.outer(row, blockIdx.x), a.failure);
}

template <kv::Form Form, bool Write>
__global__ void store(Append a) {
    store_row<Form, Write>(a, blockIdx.y, {a.pages, a.first + blockIdx.y});
}

template <kv::Form Form, bool Write, class Lanes>
__global__ void store_lanes(Append a, Lanes block) {
    if constexpr (requires { block.writes(blockIdx.y); }) {
        if (!block.writes(blockIdx.y)) return;
    }
    store_row<Form, Write>(a, block.first_row + blockIdx.y, block[blockIdx.y]);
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
    if (!valid(a) || (Form == kv::Form::nvfp4_g16_paged && a.dim % kv::nvfp4_paged_head_alignment != 0U))
        return invalid;
    if (device_position && a.count != 1U) return invalid;
    if constexpr (Form == kv::Form::bf16) {
        return enqueue_bf16(a, AppendRows{a.pages, a.first, device_position, 0U, a.count}, 0U, a.count, stream);
    } else {
        if (device_position)
            return enqueue_lanes<Form>(a, AppendRows{a.pages, a.first, device_position, 0U, a.count}, stream);
        const dim3 grid(a.heads, a.count, 2U);
        store<Form, false><<<grid, 32U, 0U, stream>>>(a);
        if (const auto status = last_error(); status != success) return status;
        store<Form, true><<<grid, 32U, 0U, stream>>>(a);
        return last_error();
    }
}

template <kv::Form Form, class Lanes>
Error enqueue_lanes(Append a, const Lanes& block, Stream stream) {
    if constexpr (Form == kv::Form::nvfp4_g16_paged)
        if (a.dim == 0U || a.dim % kv::nvfp4_paged_head_alignment != 0U) return invalid;
    if constexpr (Form == kv::Form::bf16) {
        return enqueue_bf16(a, block, block.first_row, block.count, stream);
    } else {
        const dim3 grid(a.heads, block.count, 2U);
        store_lanes<Form, false><<<grid, 32U, 0U, stream>>>(a, block);
        if (const auto status = last_error(); status != success) return status;
        store_lanes<Form, true><<<grid, 32U, 0U, stream>>>(a, block);
        return last_error();
    }
}

}  // namespace strix::attn_core::paged_kv

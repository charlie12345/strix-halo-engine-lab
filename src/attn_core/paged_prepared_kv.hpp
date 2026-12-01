#pragma once

#include "attn_core/kv_pack_head.hpp"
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

template <kv::Form Form, bool Write>
__device__ void store_row(Append a, unsigned input_row, unsigned position) {
    if constexpr (Write) {
        if (*a.failure != 0U) return;
    }
    const rows::Row<Form> layout{a.heads, a.dim};
    const auto slot = a.wrapped ? position % a.slots : position;
    const bool value = blockIdx.z != 0U;
    const std::size_t offset = (std::size_t{input_row} * a.heads + blockIdx.x) * a.dim;
    struct Bf16Source {
        const float* data;
        __device__ std::uint16_t operator[](unsigned i) const {
            return weight::scalar_float::bf16_encode(data[i]);
        }
    };
    auto* row = a.pages.row(slot, value, layout.bytes());
    kv_pack::pack_head<Form, Write>(Bf16Source{(value ? a.values : a.keys) + offset}, a.dim,
                                    layout.codes(row, blockIdx.x), layout.scales(row, blockIdx.x),
                                    layout.outer(row, blockIdx.x), a.failure);
}

template <kv::Form Form, bool Write>
__global__ void store(Append a) {
    store_row<Form, Write>(a, blockIdx.y, a.first + blockIdx.y);
}

template <kv::Form Form, bool Write>
__global__ void store_lanes(Append a, rows::LaneBlock block) {
    const auto lane = block.lanes[blockIdx.y];
    a.pages = lane.pages;
    store_row<Form, Write>(a, block.first_row + blockIdx.y, lane.position);
}

inline bool valid(Append a) {
    return a.pages && a.keys && a.values && a.failure && a.count != 0U && a.count <= 65535U &&
           a.heads != 0U && a.dim != 0U && a.dim <= 256U && a.dim % 32U == 0U &&
           a.first <= UINT32_MAX - a.count &&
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

template <kv::Form Form>
Error enqueue(Append a, Stream stream) {
    if (!valid(a)) return invalid;
    const dim3 grid(a.heads, a.count, 2U);
    if constexpr (Form != kv::Form::bf16) {
        store<Form, false><<<grid, 32U, 0U, stream>>>(a);
        if (const auto status = last_error(); status != success) return status;
    }
    store<Form, true><<<grid, 32U, 0U, stream>>>(a);
    return last_error();
}

template <kv::Form Form>
Error enqueue_lanes(Append a, const rows::LaneBlock& block, Stream stream) {
    const dim3 grid(a.heads, block.count, 2U);
    if constexpr (Form != kv::Form::bf16) {
        store_lanes<Form, false><<<grid, 32U, 0U, stream>>>(a, block);
        if (const auto status = last_error(); status != success) return status;
    }
    store_lanes<Form, true><<<grid, 32U, 0U, stream>>>(a, block);
    return last_error();
}

}  // namespace strix::attn_core::paged_kv

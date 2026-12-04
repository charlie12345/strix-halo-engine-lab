#pragma once

// HIP body of the one-pass DFlash top-k (row_ops::TopOnePass): one launch, one 256-thread workgroup per proposal row,
// register lists per thread, LDS halving merge, thread 0 writes the row's K entries. Home: HIP backend of the shared
// DFlash top-k; the scan / absorb / store logic is the shared TopOnePass (spec/dflash/dflash_rows.hpp).

#include <hip/hip_runtime.h>

#include "spec/dflash/dflash_rows.hpp"

#include <utility>

namespace strix::spec::dflash::row_ops {

template <unsigned K>
__global__ __launch_bounds__(TopOnePass::threads) void top_k_onepass_kernel(TopOnePass pass) {
    constexpr unsigned T = TopOnePass::threads;
    __shared__ float values[T * K];
    __shared__ std::uint32_t ids[T * K];
    const unsigned t = threadIdx.x, row = blockIdx.x;
    RegTopList<K> list;
    pass.scan(row, t, list);
    // Writers [s, 2s) publish, readers [0, s) absorb; a level's writes never touch slots read at an earlier level.
    for (unsigned s = T / 2U; s > 0U; s >>= 1U) {
        if (t >= s && t < 2U * s) TopOnePass::store(list, values + t * K, ids + t * K);
        __syncthreads();
        if (t < s) TopOnePass::absorb(list, values + (t + s) * K, ids + (t + s) * K);
    }
    if (t == 0U) TopOnePass::store(list, pass.out_values + std::size_t{row} * K, pass.out_ids + std::size_t{row} * K);
}

namespace detail {
template <unsigned K>
inline bool launch_top_k_onepass_if(unsigned k, unsigned rows, const TopOnePass& pass, hipStream_t stream) {
    if (k != K) return false;
    top_k_onepass_kernel<K><<<rows, TopOnePass::threads, 0, stream>>>(pass);
    return true;
}

template <unsigned... I>
inline hipError_t launch_top_k_onepass(std::integer_sequence<unsigned, I...>, unsigned k, unsigned rows,
                                       const TopOnePass& pass, hipStream_t stream) {
    const bool launched = (launch_top_k_onepass_if<I + 1U>(k, rows, pass, stream) || ...);
    return launched ? hipGetLastError() : hipErrorInvalidValue;
}
}  // namespace detail

// k in [1, kMaxTopK]; rows proposal rows. Output layout [rows][k] (the 3-stage path's unary_/cand_ layout).
inline hipError_t launch_top_k_onepass(unsigned k, unsigned rows, const TopOnePass& pass, hipStream_t stream) {
    if (rows == 0U) return hipSuccess;
    return detail::launch_top_k_onepass(std::make_integer_sequence<unsigned, kMaxTopK>{}, k, rows, pass, stream);
}

}  // namespace strix::spec::dflash::row_ops

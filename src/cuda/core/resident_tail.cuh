#pragma once

#include "common.cuh"
#include "strix/serve/resident_tail.hpp"

namespace strix::cuda_core::resident_tail {

// Every block enters before any dependent access, including descriptor loads and scratch writes.
// Release after the wait so a chain of small tail kernels does not all take up residency at once.
__device__ __forceinline__ PdlWaited enter() {
    const PdlWaited waited = pdl_wait();
    pdl_trigger();
    return waited;
}

template <class... KArgs, class... Args>
cudaError_t launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    return launch_pdl_smem_if(serve::resident_tail_overlap_enabled(), kernel, grid, block, 0, stream, args...);
}

} // namespace strix::cuda_core::resident_tail

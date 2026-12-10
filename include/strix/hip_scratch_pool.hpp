#pragma once
// HIP binding of the shared device scratch pool (strix/scratch_pool.hpp): the process pool of short-lived
// per-request device buffers (image rows, per-row rotary tables).
#include "strix/scratch_pool.hpp"

#include <hip/hip_runtime.h>

namespace strix::hip_scratch {

struct HipDevice {
    static void* allocate(std::size_t bytes) {
        void* p = nullptr;
        return hipMalloc(&p, bytes) == hipSuccess ? p : nullptr;
    }
    static void free(void* p) { (void)hipFree(p); }
    static void synchronize() { (void)hipDeviceSynchronize(); }
};
using Pool = scratch::Pool<HipDevice>;

// The process pool (constructed on first use, never destroyed: no device call after the runtime's teardown).
inline Pool& pool() {
    static Pool* const p = new Pool;
    return *p;
}

}  // namespace strix::hip_scratch

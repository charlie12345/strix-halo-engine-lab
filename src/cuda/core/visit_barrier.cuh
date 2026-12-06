#pragma once

#include <atomic>
#include <cstddef>

namespace strix::cuda::core::visit_barrier {

// Grid barrier of a persistent visit kernel (exec::plan_persistent_visits: one kernel per layer visit, its cut groups
// as phases). Phase p + 1 of any block starts only after every block of the grid finished phase p and its stores are
// visible, which is the ordering a launch boundary gives the split chain; each phase runs the same inline bodies, so
// the stored bits are unchanged. One zeroed word per barrier.
//
// Precondition (checked on the host with `resident` before the kernel is chosen): every block of the grid is resident
// at once. A block that could only start after another one ends would never arrive and the kernel would not finish.
// Every block crosses every barrier (no early return), and the words are zeroed before each launch, a graph replay
// included: a stale count would let a block pass without waiting.
struct Words {
    unsigned* arrived;  // [barrier], zero before the launch
    unsigned blocks;    // blocks of the grid
};

[[nodiscard]] constexpr std::size_t word_count(unsigned barriers) noexcept { return barriers; }

// All `blocks` run together when the device holds that many blocks of this kernel at once.
[[nodiscard]] constexpr bool resident(unsigned blocks, unsigned processors, unsigned blocks_per_processor) noexcept {
    return blocks != 0U && processors != 0U && blocks_per_processor != 0U &&
           blocks <= static_cast<unsigned long long>(processors) * blocks_per_processor;
}

// Process-wide owner of the barrier kernels: the words of the one stream that may launch them. Residency is checked
// per kernel, not against other resident work, so two barrier kernels of different streams must never co-run; the
// first words to claim keep the right until released (the owning backend's destruction), every other caller is
// refused and keeps its separate launches. Launches of the owner are ordered on its own stream.
inline std::atomic<const unsigned*>& owner() noexcept {
    static std::atomic<const unsigned*> words{nullptr};
    return words;
}
[[nodiscard]] inline bool claim(const unsigned* words) noexcept {
    if (!words) return false;
    const unsigned* expected = nullptr;
    return owner().compare_exchange_strong(expected, words) || expected == words;
}
inline void release(const unsigned* words) noexcept {
    const unsigned* expected = words;
    if (words) (void)owner().compare_exchange_strong(expected, nullptr);
}

#if defined(__CUDACC__)
// Called by every thread of every block, with the same barrier index in the same order.
__device__ __forceinline__ void cross(const Words& words, unsigned index) {
    __syncthreads();
    if (threadIdx.x == 0U && threadIdx.y == 0U && threadIdx.z == 0U) {
        __threadfence();  // this block's phase stores are visible to the grid before it reports
        atomicAdd(words.arrived + index, 1U);
        const volatile unsigned* const arrived = words.arrived + index;
        while (*arrived < words.blocks) {
        }
        __threadfence();
    }
    __syncthreads();
}
#endif

// Self-clearing barrier of a kernel with ONE barrier that a graph replays: `passed` counts the blocks that left the
// barrier and the last one zeroes both words, so the next launch finds them zero without a clearing node (a block
// leaves only after every block arrived, and counts itself only after it left: when the count is complete no block
// still reads `arrived`). Both words are zero before the first launch, and the host zeroes them again before the
// next launch after any failed stage (a launch that did not finish leaves a partial count, which would let blocks of
// the next launch pass early). Same residency precondition as above; and the
// device must not run two barrier kernels of different streams at once (each could hold blocks the other waits for).
struct ClearingWords {
    unsigned* arrived;
    unsigned* passed;
    unsigned blocks;
};

#if defined(__CUDACC__)
__device__ __forceinline__ void cross(const ClearingWords& words) {
    __syncthreads();
    if (threadIdx.x == 0U && threadIdx.y == 0U && threadIdx.z == 0U) {
        __threadfence();
        atomicAdd(words.arrived, 1U);
        const volatile unsigned* const arrived = words.arrived;
        while (*arrived < words.blocks) {
        }
        __threadfence();
        if (atomicAdd(words.passed, 1U) + 1U == words.blocks) {
            *words.passed = 0U;
            *words.arrived = 0U;
            __threadfence();
        }
    }
    __syncthreads();
}
#endif

}  // namespace strix::cuda::core::visit_barrier

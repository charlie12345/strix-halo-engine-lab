#pragma once

// Device half of STRIX_STEP_FAMILY_TIMER (contract in strix/serve/step_family_timer.hpp): one single-thread stamp kernel
// per family boundary, captured into graphs as an ordinary kernel node, so it times graph replays on CUDA and HIP alike.
// Host TUs get the no-op step_family of the neutral header.

#include "strix/serve/step_family_timer.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRIX_FAMILY_RT(name) hip##name
#else
#include <cuda_runtime.h>
#define STRIX_FAMILY_RT(name) cuda##name
#endif

#include <mutex>
#include <type_traits>

namespace strix::serve {
namespace family_detail {

template <int = 0>
__global__ void step_family_stamp(unsigned long long* words, unsigned family, unsigned launch_family,
                                  unsigned long long launches, unsigned round) {
#if defined(__HIPCC__)
    const std::uint64_t now = wall_clock64();
#else
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
#endif
    const auto previous = atomicExch(words, static_cast<unsigned long long>(step_family_pack(now, family)));
    const auto closed = step_family_close(previous, now);
    if (closed.family < kStepFamilies) atomicAdd(words + kFamilyTicksAt + closed.family, static_cast<unsigned long long>(closed.ticks));
    if (launches != 0ULL && launch_family < kStepFamilies) atomicAdd(words + kFamilyLaunchesAt + launch_family, launches);
    if (family < kStepFamilies) atomicAdd(words + kFamilyStampsAt + family, 1ULL);
    if (round != 0U) atomicAdd(words + kFamilyRoundsAt, 1ULL);
}

using Stream = STRIX_FAMILY_RT(Stream_t);
using Graph = STRIX_FAMILY_RT(Graph_t);

// One per process (inline function static: shared by every device TU of the binary).
class StepFamilyClock {
public:
    static StepFamilyClock& get() noexcept {
        static StepFamilyClock clock;
        return clock;
    }

    void stamp(StepFamily family, Stream stream, bool round = false) noexcept {
        STRIX_FAMILY_RT(StreamCaptureStatus) status = STRIX_FAMILY_RT(StreamCaptureStatusNone);
        Graph graph{};
#if defined(__HIPCC__)
        const auto query = hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, nullptr, nullptr);
#elif CUDART_VERSION >= 13000
        const auto query = cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, nullptr, nullptr, nullptr);
#else
        const auto query = cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, nullptr, nullptr);
#endif
        if (query != STRIX_FAMILY_RT(Success)) {
            (void)STRIX_FAMILY_RT(GetLastError)();
            ++skipped_;
            return;
        }
        auto& thread = thread_state();
        const bool capturing = status == STRIX_FAMILY_RT(StreamCaptureStatusActive);
        if (status != STRIX_FAMILY_RT(StreamCaptureStatusNone) && !capturing) {  // invalidated capture
            ++skipped_;
            return;
        }
        if (!(capturing ? words_ != nullptr : ensure())) {  // no allocation inside a capture
            ++skipped_;
            return;
        }
        unsigned long long launches = 0ULL;
        unsigned launch_family = static_cast<unsigned>(thread.family);
        std::size_t nodes = 0U;
        if (capturing) {
            if (STRIX_FAMILY_RT(GraphGetNodes)(graph, nullptr, &nodes) == STRIX_FAMILY_RT(Success)) {
                // A new capture: its nodes before the first stamp belong to the thread's family at that point.
                const std::size_t base = graph == thread.graph ? thread.nodes : 0U;
                launches = nodes >= base ? nodes - base : 0U;
            } else {
                (void)STRIX_FAMILY_RT(GetLastError)();
            }
        }
        step_family_stamp<<<1, 1, 0, stream>>>(words_, static_cast<unsigned>(family), launch_family, launches,
                                                round ? 1U : 0U);
        if (STRIX_FAMILY_RT(GetLastError)() != STRIX_FAMILY_RT(Success)) {
            ++skipped_;
            return;
        }
        thread.graph = capturing ? graph : Graph{};
        thread.nodes = capturing ? nodes + 1U : 0U;  // the stamp node itself is not a launch of the family
        thread.family = family;
        last_stream_ = stream;  // a captured stream is the one its graph replays on
        has_last_ = true;
        bind_hooks();
    }

    [[nodiscard]] static StepFamily thread_family() noexcept { return thread_state().family; }

    // Allocates the device totals (outside any capture: record_step_graph calls it before it begins one).
    bool ensure() noexcept {
        if (words_) return true;
        if (failed_) return false;
        std::lock_guard lock(mutex_);
        if (words_) return true;
        return allocate();
    }

private:
    struct ThreadState {
        Graph graph{};
        std::size_t nodes = 0U;
        StepFamily family = StepFamily::other;
    };
    static ThreadState& thread_state() noexcept {
        static thread_local ThreadState state;
        return state;
    }

    bool allocate() noexcept {
        void* words = nullptr;
        if (STRIX_FAMILY_RT(Malloc)(&words, kFamilyStateWords * sizeof(std::uint64_t)) != STRIX_FAMILY_RT(Success) ||
            STRIX_FAMILY_RT(Memset)(words, 0, kFamilyStateWords * sizeof(std::uint64_t)) != STRIX_FAMILY_RT(Success) ||
            STRIX_FAMILY_RT(DeviceSynchronize)() != STRIX_FAMILY_RT(Success)) {
            (void)STRIX_FAMILY_RT(GetLastError)();
            failed_ = true;
            return false;
        }
#if defined(__HIPCC__)
        int device = 0, khz = 0;
        if (hipGetDevice(&device) == hipSuccess &&
            hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) == hipSuccess && khz > 0)
            ticks_per_ms_ = static_cast<double>(khz);
        else
            (void)hipGetLastError();
#else
        ticks_per_ms_ = 1.0e6;  // %globaltimer counts ns
#endif
        words_ = static_cast<unsigned long long*>(words);
        return true;
    }

    void bind_hooks() noexcept {
        if (bound_) return;
        bound_ = true;
        auto& hooks = step_family_hooks();
        hooks.context = this;
        hooks.round_begin = [](void* self) {
            auto* clock = static_cast<StepFamilyClock*>(self);
            if (clock->has_last_) clock->stamp(StepFamily::other, clock->last_stream_);
        };
        hooks.round_end = [](void* self) {
            auto* clock = static_cast<StepFamilyClock*>(self);
            if (clock->has_last_) clock->stamp(StepFamily::host, clock->last_stream_, true);
        };
        hooks.read = [](void* self, StepFamilyTotals& totals, double& ticks_per_ms, std::uint64_t& skipped) {
            auto* clock = static_cast<StepFamilyClock*>(self);
            std::array<std::uint64_t, kFamilyStateWords> words{};
            if (!clock->words_ ||
                STRIX_FAMILY_RT(Memcpy)(words.data(), clock->words_, sizeof words, STRIX_FAMILY_RT(MemcpyDeviceToHost)) !=
                    STRIX_FAMILY_RT(Success)) {
                (void)STRIX_FAMILY_RT(GetLastError)();
                return false;
            }
            totals = StepFamilyTotals::from_words(words.data());
            ticks_per_ms = clock->ticks_per_ms_;
            skipped = clock->skipped_;
            return true;
        };
    }

    unsigned long long* words_ = nullptr;
    double ticks_per_ms_ = 1.0e6;
    bool failed_ = false, bound_ = false, has_last_ = false;
    Stream last_stream_{};
    std::uint64_t skipped_ = 0;
    std::mutex mutex_;
};

}  // namespace family_detail

// A family boundary on `stream` (any type convertible to the native stream; others are ignored). Off: one load.
template <class S>
inline void step_family(StepFamily family, S stream) noexcept {
    if (step_family_timer_level() == 0U) return;
    if constexpr (std::is_convertible_v<S, family_detail::Stream>)
        family_detail::StepFamilyClock::get().stamp(family, static_cast<family_detail::Stream>(stream));
}

// Before a capture begins: the totals exist, so the captured stamps have their address.
inline void step_family_prepare() noexcept {
    if (step_family_timer_level() != 0U) (void)family_detail::StepFamilyClock::get().ensure();
}

// Level 2: an eager copy or clear as its own family, then back to the family it interrupted. Captured copies stay in
// the enclosing family (a stamp between bound launches would change the captured edges the executor validates).
struct StepFamilyCopyScope {
    family_detail::Stream stream{};
    StepFamily resume = StepFamily::other;
    bool active = false;
    explicit StepFamilyCopyScope(family_detail::Stream s) noexcept : stream(s) {
        if (step_family_timer_level() < 2U) return;
        STRIX_FAMILY_RT(StreamCaptureStatus) status = STRIX_FAMILY_RT(StreamCaptureStatusNone);
        if (STRIX_FAMILY_RT(StreamIsCapturing)(stream, &status) != STRIX_FAMILY_RT(Success) ||
            status != STRIX_FAMILY_RT(StreamCaptureStatusNone)) {
            (void)STRIX_FAMILY_RT(GetLastError)();
            return;
        }
        resume = family_detail::StepFamilyClock::thread_family();
        family_detail::StepFamilyClock::get().stamp(StepFamily::copies, stream);
        active = true;
    }
    ~StepFamilyCopyScope() {
        if (active) family_detail::StepFamilyClock::get().stamp(resume, stream);
    }
    StepFamilyCopyScope(const StepFamilyCopyScope&) = delete;
    StepFamilyCopyScope& operator=(const StepFamilyCopyScope&) = delete;
};

}  // namespace strix::serve

#undef STRIX_FAMILY_RT

#endif

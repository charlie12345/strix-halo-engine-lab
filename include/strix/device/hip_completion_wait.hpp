#pragma once

#include "strix/hip_check.hpp"
#include "strix/device/completion_wait.hpp"
#include "strix/env_flags.hpp"

namespace strix::device {

[[nodiscard]] inline std::chrono::microseconds hip_completion_spin_budget() {
    static const std::chrono::microseconds budget{
        envcfg::number<unsigned>("STRIX_HIP_COMPLETION_SPIN_US", 0U, 0U, 1000U)};
    return budget;
}

namespace completion_detail {
template<bool Confirm = false, class Query, class Block>
[[nodiscard]] hipError_t hip_wait(Query query, Block block) {
    bool was_pending = false;
    const auto clear_pending = [&] {
        // Some HIP versions leave a query's transient status in the
        // thread-local error slot. Preserve any unrelated runtime error.
        if (was_pending && hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
        was_pending = false;
    };
    const auto finish = [&] {
        clear_pending();
        return block();
    };
    const auto status = wait_for_completion(hip_completion_spin_budget(), hipErrorNotReady, [&] {
        const auto result = query();
        was_pending |= result == hipErrorNotReady;
        if constexpr (Confirm) {
            if (result == hipSuccess) return finish();
        }
        return result;
    }, finish);
    if (status == hipSuccess) clear_pending();
    return status;
}
}  // namespace completion_detail

// For host consumption after submission. Keep setup, capture and teardown
// fences on their original path. Poll the existing fence without adding work.
[[nodiscard]] static inline hipError_t hip_wait_event(hipEvent_t event) {
    return completion_detail::hip_wait([&] { return hipEventQuery(event); },
                                       [&] { return hipEventSynchronize(event); });
}

[[nodiscard]] static inline hipError_t hip_wait_stream(hipStream_t stream) {
    // A stream query tells us when to take the incumbent host visibility
    // fence. A successful query leaves that fence with no pending GPU work.
    return completion_detail::hip_wait<true>([&] { return hipStreamQuery(stream); },
                                             [&] { return hipStreamSynchronize(stream); });
}

}  // namespace strix::device

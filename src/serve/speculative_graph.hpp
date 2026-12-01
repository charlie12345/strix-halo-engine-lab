#pragma once

#include "core/pointwise.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/speculative_frontier.hpp"

namespace strix::serve {

[[nodiscard]] inline bool speculative_graph_lookahead_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SPECULATIVE_LOOKAHEAD", true, EnvFlagMatch::exact);
    return enabled;
}

struct AdvanceSpeculativeFrontier {
    const exec::ResidentDraftVerifyInput* input;
    const exec::DraftGraphInput* context;
    const exec::ResidentDraftVerifyOutput* reply;
    spec::SpeculativeFrontier* next;
    unsigned width;
    unsigned draft_block;

    __device__ void operator()(std::size_t) const {
        *next = spec::next_speculative_frontier(*input, *context, *reply, width, draft_block);
    }
};

inline void advance_speculative_frontier(AdvanceSpeculativeFrontier work, device::native::Stream stream) {
    device::native::check(core::pointwise::elements(1U, work, stream), "advance speculative frontier");
}

// The result copy precedes the in-graph event. Waiting for that event can
// release the host while the same stream computes the next proposal.
class SpeculativeReplyFence {
public:
    SpeculativeReplyFence() = default;
    SpeculativeReplyFence(const SpeculativeReplyFence&) = delete;
    SpeculativeReplyFence& operator=(const SpeculativeReplyFence&) = delete;
    ~SpeculativeReplyFence() {
#if defined(__HIPCC__)
        if (event_) (void)hipEventDestroy(event_);
#else
        if (event_) (void)cudaEventDestroy(event_);
#endif
    }

    void reserve() {
        if (event_) return;
#if defined(__HIPCC__)
        device::native::check(hipEventCreateWithFlags(&event_, hipEventDisableTiming | hipEventReleaseToSystem),
                              "allocate speculative reply event");
#else
        device::native::check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming | cudaEventBlockingSync),
                              "allocate speculative reply event");
#endif
    }

    void record(device::native::Stream stream, bool capturing) const {
#if defined(__HIPCC__)
        // Plain hipEventRecord participates in stream capture dependencies.
        // An explicit node records an event the host can observe on replay.
        if (capturing) {
            hipStreamCaptureStatus status{};
            hipGraph_t graph{};
            const hipGraphNode_t* dependencies{};
            std::size_t count{};
            device::native::check(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, &dependencies, &count),
                                  "find speculative reply capture point");
            hipGraphNode_t node{};
            device::native::check(hipGraphAddEventRecordNode(&node, graph, dependencies, count, event_),
                                  "add speculative reply event to graph");
            device::native::check(hipStreamUpdateCaptureDependencies(stream, &node, 1U, hipStreamSetCaptureDependencies),
                                  "link speculative graph tail");
        } else {
            device::native::check(hipEventRecord(event_, stream), "record speculative reply event");
        }
#else
        device::native::check(cudaEventRecordWithFlags(event_, stream, capturing ? cudaEventRecordExternal : 0U),
                              "record speculative reply event");
#endif
    }

    void wait() const {
#if defined(__HIPCC__)
        device::native::check(hipEventSynchronize(event_), "receive speculative reply");
#else
        device::native::check(cudaEventSynchronize(event_), "receive speculative reply");
#endif
    }

private:
#if defined(__HIPCC__)
    hipEvent_t event_{};
#else
    cudaEvent_t event_{};
#endif
};

}  // namespace strix::serve

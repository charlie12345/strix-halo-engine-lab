#pragma once

// Device stage clock of STRIX_SERVE_STEP_BUDGET (strix/serve/step_budget.hpp): timing events recorded on the issuing
// stream at stage boundaries, resolved later with a non-blocking query. No arithmetic, no graph node (a mark on a
// capturing stream is skipped), no wait. Without an active budget a mark is one null thread-local load.

#include "strix/serve/step_budget.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "strix/device/runtime.hpp"

#if defined(__HIPCC__)
#define STRIX_STAGE_RT(name) hip##name
#else
#define STRIX_STAGE_RT(name) cuda##name
#endif

#include <array>
#include <cstdint>
#include <memory>

namespace strix::serve {

class DeviceStageClock {
public:
    using Stream = device::native::Stream;
    using Event = STRIX_STAGE_RT(Event_t);
    static constexpr unsigned kSlots = 4U, kMarks = 512U;

    static void mark(StepStage stage, Stream stream) noexcept {
        auto* budget = StepBudget::active();
        if (!budget) return;
        if (auto* clock = of_thread()) clock->record(*budget, stage, stream);
    }

    ~DeviceStageClock() {
        for (auto& slot : slots_)
            for (auto event : slot.events)
                if (event) (void)STRIX_STAGE_RT(EventDestroy)(event);
    }

private:
    struct Slot {
        std::uint64_t step = 0, seq = 0;
        unsigned used = 0;
        bool pending = false;
        std::array<Event, kMarks> events{};
        std::array<StepStage, kMarks> stages{};
    };

    static DeviceStageClock* of_thread() noexcept {
        static thread_local std::unique_ptr<DeviceStageClock> clock;
        static thread_local bool failed = false;
        if (!clock && !failed) {
            auto created = std::make_unique<DeviceStageClock>();
            if (created->create()) clock = std::move(created);
            else failed = true;
        }
        return clock.get();
    }

    bool create() noexcept {
        if (STRIX_STAGE_RT(GetDevice)(&device_) != STRIX_STAGE_RT(Success)) return fail();
        for (auto& slot : slots_)
            for (auto& event : slot.events)
                if (STRIX_STAGE_RT(EventCreate)(&event) != STRIX_STAGE_RT(Success)) return fail();
        return true;
    }
    static bool fail() noexcept {
        (void)STRIX_STAGE_RT(GetLastError)();
        return false;
    }

    static void idle_hook(void* self) noexcept {
        auto* clock = static_cast<DeviceStageClock*>(self);
        if (auto* budget = StepBudget::active(); budget && clock->last_stream_set_)
            clock->record(*budget, StepStage::idle, clock->last_stream_);
    }
    static void end_hook(void* self) noexcept {
        auto* clock = static_cast<DeviceStageClock*>(self);
        if (auto* budget = StepBudget::active(); budget && clock->last_stream_set_)
            clock->record(*budget, StepStage::between, clock->last_stream_);
    }

    void record(StepBudget& budget, StepStage stage, Stream stream) noexcept {
        const auto begin = CohortHostStep::now();
        auto& device = budget.device();
        if (budget.hooks().context != this) budget.hooks() = {this, &idle_hook, &end_hook};
        int current = -1;
        STRIX_STAGE_RT(StreamCaptureStatus) capture = STRIX_STAGE_RT(StreamCaptureStatusNone);
        if (STRIX_STAGE_RT(GetDevice)(&current) != STRIX_STAGE_RT(Success) || current != device_ ||
            STRIX_STAGE_RT(StreamIsCapturing)(stream, &capture) != STRIX_STAGE_RT(Success) ||
            capture != STRIX_STAGE_RT(StreamCaptureStatusNone)) {
            (void)STRIX_STAGE_RT(GetLastError)();
            ++device.skipped_capture;
            device.mark_host_ns += CohortHostStep::now() - begin;
            return;
        }
        if (open_ == nullptr || open_->step != budget.step_id()) open(budget);
        if (open_->used == kMarks) {
            ++device.overflow;
        } else if (STRIX_STAGE_RT(EventRecord)(open_->events[open_->used], stream) == STRIX_STAGE_RT(Success)) {
            open_->stages[open_->used++] = stage;
            ++device.marks;
            last_stream_ = stream;
            last_stream_set_ = true;
        } else {
            (void)STRIX_STAGE_RT(GetLastError)();
            ++device.skipped_capture;
        }
        device.mark_host_ns += CohortHostStep::now() - begin;
    }

    void open(StepBudget& budget) noexcept {
        if (open_ != nullptr) open_->pending = open_->used != 0U;
        resolve(budget.device());
        auto& next = slots_[(seq_ + 1U) % kSlots];
        if (next.pending) {  // the device is kSlots steps behind: drop the oldest rather than wait
            next.pending = false;
            ++budget.device().dropped_steps;
        }
        next.step = budget.step_id();
        next.seq = ++seq_;
        next.used = 0U;
        open_ = &next;
    }

    // Oldest first; stops at the first slot whose last event has not completed.
    void resolve(StepBudgetDevice& device) noexcept {
        for (std::uint64_t seq = seq_ >= kSlots ? seq_ - kSlots + 1U : 1U; seq <= seq_; ++seq) {
            auto& slot = slots_[seq % kSlots];
            if (!slot.pending || slot.seq != seq) continue;
            const auto status = STRIX_STAGE_RT(EventQuery)(slot.events[slot.used - 1U]);
            if (status == STRIX_STAGE_RT(ErrorNotReady)) return;
            slot.pending = false;
            if (status != STRIX_STAGE_RT(Success)) {
                (void)STRIX_STAGE_RT(GetLastError)();
                ++device.dropped_steps;
                continue;
            }
            float ms = 0.0F;
            // The device time between the previous step's last mark and this step's first mark.
            const auto& previous = slots_[(seq - 1U) % kSlots];
            if (seq > 1U && previous.seq == seq - 1U && previous.step + 1U == slot.step && previous.used != 0U &&
                !previous.pending &&
                STRIX_STAGE_RT(EventElapsedTime)(&ms, previous.events[previous.used - 1U], slot.events[0]) ==
                    STRIX_STAGE_RT(Success))
                device.ms[static_cast<std::size_t>(previous.stages[previous.used - 1U])] += ms;
            for (unsigned i = 0; i + 1U < slot.used; ++i)
                if (STRIX_STAGE_RT(EventElapsedTime)(&ms, slot.events[i], slot.events[i + 1U]) == STRIX_STAGE_RT(Success))
                    device.ms[static_cast<std::size_t>(slot.stages[i])] += ms;
            (void)STRIX_STAGE_RT(GetLastError)();
            ++device.steps;
        }
    }

    std::array<Slot, kSlots> slots_{};
    Slot* open_ = nullptr;
    std::uint64_t seq_ = 0;
    int device_ = -1;
    Stream last_stream_{};
    bool last_stream_set_ = false;
};

inline void step_stage(StepStage stage, device::native::Stream stream) noexcept { DeviceStageClock::mark(stage, stream); }

}  // namespace strix::serve

#undef STRIX_STAGE_RT

#else

namespace strix::serve {
template <class Stream>
inline void step_stage(StepStage, Stream) noexcept {}
}  // namespace strix::serve

#endif

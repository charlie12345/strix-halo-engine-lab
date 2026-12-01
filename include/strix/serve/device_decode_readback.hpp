#pragma once

#include "strix/device/runtime.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/device_side_stream.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#if defined(__HIPCC__)
#define STRIX_SERVE_RT(name) hip##name
#else
#define STRIX_SERVE_RT(name) cuda##name
#endif
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace strix::serve {

// One pinned reply per serial forward owner. The completion event covers
// the reply DMA and compute, including mapped HIP picks.
// A failed setup leaves the caller's ordinary completion path available.
class DeviceDecodeReadback {
public:
    struct NoMainWork {
        void operator()() const noexcept {}
    };

    DeviceDecodeReadback() = default;
    DeviceDecodeReadback(const DeviceDecodeReadback&) = delete;
    DeviceDecodeReadback& operator=(const DeviceDecodeReadback&) = delete;

    ~DeviceDecodeReadback() {
        side_.drain_on_error();
        if (event_) (void)STRIX_SERVE_RT(EventDestroy)(event_);
        if (storage_) unpin(storage_);
    }

    [[nodiscard]] bool reserve(std::size_t words) noexcept {
        if (attempted_) return storage_ && event_ && words <= words_;
        attempted_ = true;
        if (words == 0U || words > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)) return false;
        void* address = nullptr;
#if defined(__HIPCC__)
        const auto pinned = hipHostMalloc(&address, words * sizeof(std::uint32_t), hipHostMallocDefault);
        constexpr auto flags = hipEventDisableTiming | hipEventReleaseToSystem;
#else
        const auto pinned = cudaMallocHost(&address, words * sizeof(std::uint32_t));
        constexpr auto flags = cudaEventDisableTiming | cudaEventBlockingSync;
#endif
        if (pinned != STRIX_SERVE_RT(Success)) {
            (void)STRIX_SERVE_RT(GetLastError)();
            return false;
        }
        STRIX_SERVE_RT(Event_t) created{};
        if (STRIX_SERVE_RT(EventCreateWithFlags)(&created, flags) != STRIX_SERVE_RT(Success)) {
            (void)STRIX_SERVE_RT(GetLastError)();
            unpin(address);
            return false;
        }
        event_ = created;
        storage_ = static_cast<std::uint32_t*>(address);
        std::uninitialized_default_construct_n(storage_, words);
        words_ = words;
        return true;
    }

    [[nodiscard]] DeviceSideStream& side_stream() noexcept { return side_; }

    template <class Enqueue, class MainWork>
    [[nodiscard]] std::span<const std::uint32_t> receive(device::native::Stream stream, DecodeOverlap& overlap,
                                                       std::size_t words, Enqueue enqueue, MainWork main_work) {
        if (!storage_ || words > words_) throw std::logic_error("decode readback: incomplete staging storage");
        // Keep the element type explicit so nvcc does not emit a deduced builtin trait in host signatures.
        const std::span<std::uint32_t> reply{storage_, words};
        const auto transfer = [&](device::native::Stream lane) {
            enqueue(reply, [lane](std::span<std::uint32_t> field, const void* source) {
                device::native::copy(field.data(), source, field.size_bytes(), device::native::device_to_host, lane);
            });
        };
        try {
            // A finished epilogue leaves only the copy, so there is no useful fork.
            if (std::is_same_v<MainWork, NoMainWork> || !side_.run(stream, transfer, main_work)) {
                main_work();
                transfer(stream);
            }
            device::native::check(STRIX_SERVE_RT(EventRecord)(event_, stream), "record decode reply");
            overlap.prepare_next();
            device::native::check(STRIX_SERVE_RT(EventSynchronize)(event_), "wait for decode reply");
            side_.retire();
        } catch (...) {
            side_.drain_on_error();
            // A transfer may still own the address. Retain it when a failed
            // stream cannot confirm retirement, as for other pinned replies.
            if (STRIX_SERVE_RT(StreamSynchronize)(stream) != STRIX_SERVE_RT(Success)) storage_ = nullptr;
            throw;
        }
        return reply;
    }

    template <class Enqueue>
    [[nodiscard]] std::span<const std::uint32_t> receive(device::native::Stream stream, DecodeOverlap& overlap,
                                                       std::size_t words, Enqueue enqueue) {
        return receive(stream, overlap, words, enqueue, NoMainWork{});
    }

private:
    static void unpin(void* address) noexcept {
#if defined(__HIPCC__)
        (void)hipHostFree(address);
#else
        (void)cudaFreeHost(address);
#endif
    }

    DeviceSideStream side_;
    STRIX_SERVE_RT(Event_t) event_{};
    std::uint32_t* storage_ = nullptr;
    std::size_t words_ = 0;
    bool attempted_ = false;
};

}  // namespace strix::serve
#undef STRIX_SERVE_RT
#endif

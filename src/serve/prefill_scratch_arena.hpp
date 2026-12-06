#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace strix::serve {

// One slab for an eager, serial prefill owner. Subranges are reused in stream
// order, including the readback of a preceding block's completion record.
// The slab's address is stable until the drained owner and its leases die.
class PrefillScratchArena {
public:
    PrefillScratchArena() = default;
    PrefillScratchArena(const PrefillScratchArena&) = delete;
    PrefillScratchArena& operator=(const PrefillScratchArena&) = delete;

    [[nodiscard]] std::shared_ptr<void> reserve(hipStream_t stream, std::uint64_t bytes) {
        if (bytes == 0U || bytes > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("invalid prefill scratch arena size");
        if (storage_) {
            if (stream != stream_ || bytes > capacity_)
                throw std::logic_error("prefill scratch arena exceeds its stream or capacity");
            return storage_;
        }
        hipStreamCaptureStatus capture{};
        check(hipStreamIsCapturing(stream, &capture));
        if (capture != hipStreamCaptureStatusNone)
            throw std::logic_error("prefill scratch arena requires a stream outside capture");
        void* address = nullptr;
        check(hipMalloc(&address, static_cast<std::size_t>(bytes)));
        storage_ = {address, [](void* allocation) { (void)hipFree(allocation); }};
        stream_ = stream;
        capacity_ = bytes;
        return storage_;
    }

private:
    static void check(hipError_t status) {
        if (status != hipSuccess)
            throw std::runtime_error(std::string("prefill scratch arena: ") + hipGetErrorString(status));
    }

    hipStream_t stream_{};
    std::uint64_t capacity_{};
    std::shared_ptr<void> storage_;
};

}  // namespace strix::serve

#pragma once
// Process-wide device scratch for short-lived per-request buffers (image rows, per-row rotary tables): grow-only
// capacity that is reused instead of one hipMalloc and one hipFree per request.
//
// Lifetime rule. A buffer given back may still be read by kernels its request enqueued on streams this pool does not
// know, so it is not handed out again at once: release() only parks it (no device call). Parked buffers become
// reusable together, after one device drain, and that drain runs only when acquire() finds no reusable buffer of the
// size and the parked set is over its budget (kParkedBuffers buffers or kParkedBytes bytes). Below the budget
// acquire() takes new capacity instead. A request therefore costs no allocation, no free and no device-wide
// synchronisation in the steady state; the drain that used to run at every release runs once per budget of requests.
//
// Sizes are rounded up to a power of two (at least 4 KiB) so requests of different images share capacity. The pool
// is never destroyed (no device call after the runtime's teardown); trim() frees what is reusable.
//
// Bound. The reusable set holds at most kReusableBytes: when a drain makes buffers reusable, the oldest reusable
// buffers above that are freed (they are drained, so no reader is left). The pool therefore keeps the capacity of the
// current load and gives back what an earlier, larger one left behind.
//
// This header is the device-neutral rule (Device supplies allocate / free / synchronize); the HIP binding and the
// process pool are in strix/hip_scratch_pool.hpp.
#include <cstddef>
#include <mutex>
#include <vector>

namespace strix::scratch {

inline constexpr std::size_t kParkedBuffers = 16;
inline constexpr std::size_t kParkedBytes = std::size_t{256} << 20U;
inline constexpr std::size_t kReusableBytes = std::size_t{256} << 20U;
inline constexpr std::size_t kMinBytes = 4096;

constexpr std::size_t size_class(std::size_t bytes) noexcept {
    std::size_t c = kMinBytes;
    while (c < bytes && c <= (static_cast<std::size_t>(-1) >> 1U)) c <<= 1U;
    return c < bytes ? bytes : c;
}

struct Stats {
    std::size_t allocations = 0, reuses = 0, drains = 0, frees = 0;   // totals since process start
    std::size_t reusable = 0, parked = 0, reusable_bytes = 0, parked_bytes = 0;
};

// Device: static void* allocate(std::size_t) (nullptr: no room), static void free(void*), static void synchronize().
template <class Device> class Pool {
public:
    // A device buffer of at least `bytes` (bytes > 0). nullptr when the device has no room (after a drain of the
    // parked buffers and a release of every reusable buffer were tried: see allocate()).
    void* acquire(std::size_t bytes) {
        if (bytes == 0) return nullptr;
        const std::size_t want = size_class(bytes);
        {
            const std::lock_guard lock(mutex_);
            if (void* p = take(want)) return p;
            const bool over = parked_.size() >= kParkedBuffers || parked_bytes_ >= kParkedBytes;
            if (!over) return allocate(want);
        }
        drain();
        const std::lock_guard lock(mutex_);
        if (void* p = take(want)) return p;
        return allocate(want);
    }
    // Gives a buffer of acquire() back. Its readers may still run: it is parked, not reused, until the next drain.
    void release(void* p) noexcept {
        if (p == nullptr) return;
        const std::lock_guard lock(mutex_);
        for (auto it = live_.begin(); it != live_.end(); ++it) {
            if (it->p != p) continue;
            parked_bytes_ += it->bytes;
            parked_.push_back(*it);
            live_.erase(it);
            return;
        }
    }
    // Waits for every stream of the device, then makes the parked buffers reusable.
    void drain() noexcept {
        std::vector<Buffer> waiting;
        {
            const std::lock_guard lock(mutex_);
            waiting.swap(parked_);
            parked_bytes_ = 0;
            ++stats_.drains;
        }
        // Buffers parked after the swap were not covered by this wait: they stay parked.
        Device::synchronize();
        std::vector<Buffer> out;
        {
            const std::lock_guard lock(mutex_);
            for (const Buffer& b : waiting) {
                reusable_bytes_ += b.bytes;
                reusable_.push_back(b);
            }
            shed(out);
        }
        for (const Buffer& b : out) Device::free(b.p);
    }
    // Frees the reusable buffers (parked ones first drain). For a caller that gives the memory back.
    void trim() noexcept {
        drain();
        std::vector<Buffer> out;
        {
            const std::lock_guard lock(mutex_);
            out.swap(reusable_);
            reusable_bytes_ = 0;
            stats_.frees += out.size();
        }
        for (const Buffer& b : out) Device::free(b.p);
    }
    [[nodiscard]] Stats stats() const {
        const std::lock_guard lock(mutex_);
        Stats s = stats_;
        s.reusable = reusable_.size();
        s.parked = parked_.size();
        s.reusable_bytes = reusable_bytes_;
        s.parked_bytes = parked_bytes_;
        return s;
    }

private:
    struct Buffer {
        void* p = nullptr;
        std::size_t bytes = 0;
    };
    // The smallest reusable buffer that holds `want` bytes and is not more than four times larger.
    void* take(std::size_t want) {
        std::size_t best = reusable_.size();
        for (std::size_t i = 0; i < reusable_.size(); ++i)
            if (reusable_[i].bytes >= want && reusable_[i].bytes / 4U <= want && (best == reusable_.size() || reusable_[i].bytes < reusable_[best].bytes))
                best = i;
        if (best == reusable_.size()) return nullptr;
        const Buffer b = reusable_[best];
        reusable_.erase(reusable_.begin() + static_cast<std::ptrdiff_t>(best));
        reusable_bytes_ -= b.bytes;
        live_.push_back(b);
        ++stats_.reuses;
        return b.p;
    }
    // Moves the oldest reusable buffers above kReusableBytes to `out` (the caller frees them). Mutex held.
    void shed(std::vector<Buffer>& out) {
        std::size_t n = 0;
        while (n < reusable_.size() && reusable_bytes_ > kReusableBytes) reusable_bytes_ -= reusable_[n++].bytes;
        if (n == 0) return;
        out.assign(reusable_.begin(), reusable_.begin() + static_cast<std::ptrdiff_t>(n));
        reusable_.erase(reusable_.begin(), reusable_.begin() + static_cast<std::ptrdiff_t>(n));
        stats_.frees += n;
    }
    void* allocate(std::size_t want) {
        void* p = Device::allocate(want);
        if (p == nullptr) {
            // No room. The parked buffers first: the caller holds the mutex, so none is parked during this wait and
            // one device drain covers them all. One of them may serve the request as it is.
            if (!parked_.empty()) {
                Device::synchronize();
                ++stats_.drains;
                for (const Buffer& b : parked_) {
                    reusable_bytes_ += b.bytes;
                    reusable_.push_back(b);
                }
                parked_.clear();
                parked_bytes_ = 0;
                if (void* q = take(want)) {
                    std::vector<Buffer> out;
                    shed(out);
                    for (const Buffer& b : out) Device::free(b.p);
                    return q;
                }
            }
            // Then give the device back what the pool holds reusable, and try once more.
            for (const Buffer& b : reusable_) Device::free(b.p);
            stats_.frees += reusable_.size();
            reusable_.clear();
            reusable_bytes_ = 0;
            p = Device::allocate(want);
            if (p == nullptr) return nullptr;
        }
        live_.push_back({p, want});
        ++stats_.allocations;
        return p;
    }

    mutable std::mutex mutex_;
    std::vector<Buffer> live_, parked_, reusable_;
    std::size_t parked_bytes_ = 0, reusable_bytes_ = 0;
    Stats stats_;
};

}  // namespace strix::scratch

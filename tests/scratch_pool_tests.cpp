// Host test of the device scratch pool rule (strix/scratch_pool.hpp) on a counting device: a request's buffers are
// reused, never handed out while a reader may still run, and the device drain is amortised over a budget of requests.
#include "strix/scratch_pool.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace strix::scratch;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Counting {
    static inline std::size_t allocations = 0, frees = 0, drains = 0, live_bytes = 0, limit = static_cast<std::size_t>(-1);
    static inline std::mutex mutex;
    static void reset() { allocations = frees = drains = live_bytes = 0, limit = static_cast<std::size_t>(-1); }
    static void* allocate(std::size_t bytes) {
        const std::lock_guard lock(mutex);
        if (live_bytes + bytes > limit) return nullptr;
        auto* p = static_cast<std::size_t*>(std::malloc(std::max(bytes, sizeof(std::size_t))));
        *p = bytes;
        live_bytes += bytes;
        ++allocations;
        return p;
    }
    static void free(void* p) {
        const std::lock_guard lock(mutex);
        live_bytes -= *static_cast<std::size_t*>(p);
        ++frees;
        std::free(p);
    }
    static void synchronize() {
        const std::lock_guard lock(mutex);
        ++drains;
    }
};
using TestPool = Pool<Counting>;

void size_classes() {
    require(size_class(1) == kMinBytes && size_class(kMinBytes) == kMinBytes, "small sizes share the minimum class");
    require(size_class(kMinBytes + 1) == 2 * kMinBytes, "sizes round up to a power of two");
    require(size_class((std::size_t{1} << 20U) + 1) == std::size_t{2} << 20U, "1 MiB + 1 is the 2 MiB class");
    const std::size_t huge = (static_cast<std::size_t>(-1) >> 1U) + 5U;
    require(size_class(huge) == huge, "a size with no power of two above it is kept");
}

void parked_is_not_reused() {
    Counting::reset();
    TestPool pool;
    void* a = pool.acquire(10000);
    require(a != nullptr && pool.acquire(0) == nullptr, "a buffer, and none for zero bytes");
    pool.release(a);
    pool.release(a);        // a second release of the same buffer is ignored
    pool.release(nullptr);
    require(pool.stats().parked == 1 && pool.stats().reusable == 0, "release parks");
    void* b = pool.acquire(10000);
    require(b != a, "a parked buffer is not handed out: its readers may still run");
    require(Counting::drains == 0 && Counting::allocations == 2, "below the budget a request takes new capacity, no drain");
    pool.drain();
    require(Counting::drains == 1 && pool.stats().reusable == 1 && pool.stats().parked == 0, "a drain makes parked reusable");
    void* c = pool.acquire(9000);  // same class
    require(c == a && Counting::allocations == 2 && pool.stats().reuses == 1, "the drained buffer is reused");
    pool.release(b);
    pool.release(c);
    pool.trim();
    require(Counting::frees == 2 && Counting::live_bytes == 0 && pool.stats().reusable == 0, "trim frees after a drain");
}

void steady_state_is_amortised() {
    Counting::reset();
    TestPool pool;
    // One request = two buffers (rows and a rotary table), released together.
    constexpr std::size_t requests = 400;
    for (std::size_t r = 0; r < requests; ++r) {
        void* rows = pool.acquire(3U << 20U);
        void* table = pool.acquire(200000);
        require(rows && table && rows != table, "two buffers per request");
        pool.release(table);
        pool.release(rows);
    }
    const Stats s = pool.stats();
    // The parked budget is kParkedBuffers buffers: one drain per kParkedBuffers / 2 requests, and the capacity stops
    // growing after the first budget.
    require(Counting::drains <= requests * 2U / kParkedBuffers + 1U, "the drain is amortised over the parked budget");
    require(Counting::allocations <= 2U * kParkedBuffers, "capacity is bounded by the budget, not by the request count");
    require(s.reuses >= 2U * requests - 2U * kParkedBuffers, "the steady state reuses");
    require(Counting::frees == 0, "nothing is freed per request");
    pool.trim();
    require(Counting::live_bytes == 0, "trim returns every buffer");
}

void byte_budget_and_fit() {
    Counting::reset();
    TestPool pool;
    // Two 128 MiB buffers reach the byte budget well before the buffer count.
    void* a = pool.acquire(std::size_t{128} << 20U);
    void* b = pool.acquire(std::size_t{128} << 20U);
    pool.release(a);
    pool.release(b);
    require(Counting::drains == 0, "no drain at release");
    void* c = pool.acquire(std::size_t{128} << 20U);
    require(Counting::drains == 1 && (c == a || c == b) && Counting::allocations == 2, "the byte budget drains and reuses");
    // A small request does not take a buffer more than four times its class.
    void* d = pool.acquire(4096);
    require(d != a && d != b && Counting::allocations == 3, "a small request does not pin a large buffer");
    pool.release(c);
    pool.release(d);
    pool.trim();
    require(Counting::live_bytes == 0, "trim returns every buffer");
}

// The reusable set is capped: a drain frees the oldest reusable buffers above kReusableBytes, the newest stay.
void reusable_is_capped() {
    Counting::reset();
    TestPool pool;
    constexpr std::size_t each = std::size_t{64} << 20U;
    std::vector<void*> held;
    for (unsigned i = 0; i < 6; ++i) held.push_back(pool.acquire(each));
    for (void* p : held) pool.release(p);
    require(Counting::frees == 0 && pool.stats().parked == 6, "release parks, nothing is freed");
    pool.drain();
    const Stats s = pool.stats();
    require(s.reusable_bytes == kReusableBytes && s.reusable == 4 && Counting::frees == 2 && s.frees == 2,
            "a drain frees the reusable buffers above the cap");
    require(Counting::live_bytes == kReusableBytes, "the device holds the cap, not the high-water mark");
    void* again = pool.acquire(each);
    require(again == held[2] && Counting::allocations == 6, "the oldest went back: the kept buffers serve the next request");
    pool.release(again);
    pool.trim();
    require(Counting::live_bytes == 0, "trim returns every buffer");
}

void out_of_room() {
    Counting::reset();
    TestPool pool;
    Counting::limit = 3U * kMinBytes;
    void* a = pool.acquire(kMinBytes);
    void* b = pool.acquire(kMinBytes);
    pool.release(a);
    pool.release(b);
    pool.drain();                                   // both reusable
    void* big = pool.acquire(2U * kMinBytes + 1U);  // 4-page class: only fits when the pool gives its capacity back
    require(big == nullptr && Counting::frees == 2 && pool.stats().reusable == 0, "no room: reusable capacity is freed first, then nullptr");
    void* c = pool.acquire(2U * kMinBytes);
    require(c != nullptr, "the freed capacity serves a request that fits");
    pool.release(c);
    pool.trim();
    require(Counting::live_bytes == 0, "trim returns every buffer");
}

// No room with buffers still parked (below the parked budget, so acquire() went straight to new capacity): the pool
// drains them and serves the request from them, or frees them for it, before it reports no room.
void out_of_room_drains_parked() {
    Counting::reset();
    TestPool pool;
    Counting::limit = 2U * kMinBytes;
    void* a = pool.acquire(kMinBytes);
    void* b = pool.acquire(kMinBytes);
    pool.release(a);
    pool.release(b);
    require(pool.stats().parked == 2 && Counting::drains == 0, "two parked buffers, under the budget");
    void* c = pool.acquire(kMinBytes);
    require((c == a || c == b) && Counting::drains == 1 && Counting::frees == 0 && pool.stats().parked == 0,
            "no room: the parked buffers drain and one serves the request");
    pool.release(c);
    void* big = pool.acquire(2U * kMinBytes);  // no drained buffer holds it: both are freed for it
    require(big != nullptr && Counting::drains == 2 && Counting::frees == 2 && Counting::live_bytes == 2U * kMinBytes,
            "no room: drained capacity is freed for a larger request");
    require(pool.acquire(kMinBytes) == nullptr, "nullptr only when nothing parked or reusable is left to give back");
    pool.release(big);
    pool.trim();
    require(Counting::live_bytes == 0, "trim returns every buffer");
}

void threads() {
    Counting::reset();
    TestPool pool;
    std::vector<std::thread> workers;
    for (unsigned t = 0; t < 4; ++t)
        workers.emplace_back([&pool, t] {
            for (unsigned i = 0; i < 2000; ++i) {
                void* p = pool.acquire(4096U << (i + t) % 6U);
                if (p == nullptr) std::abort();
                static_cast<unsigned char*>(p)[64] = static_cast<unsigned char>(i);  // exclusive while held (past the size header)
                pool.release(p);
            }
        });
    for (auto& w : workers) w.join();
    pool.trim();
    require(Counting::live_bytes == 0 && Counting::allocations == Counting::frees, "every buffer of every thread returns");
}
}  // namespace

int main() {
    try {
        size_classes();
        parked_is_not_reused();
        steady_state_is_amortised();
        byte_budget_and_fit();
        reusable_is_capped();
        out_of_room();
        out_of_room_drains_parked();
        threads();
    } catch (const std::exception& e) {
        std::cerr << "scratch pool tests: " << e.what() << '\n';
        return 1;
    }
    std::cout << "scratch pool tests ok\n";
    return 0;
}

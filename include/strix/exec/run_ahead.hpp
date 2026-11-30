#pragma once

#include <array>
#include <cstddef>
#include <exception>
#include <memory>
#include <semaphore>
#include <span>
#include <thread>

namespace strix::exec {

// Borrows a prepared launch and its arguments. The producer keeps them alive
// until submission retires. Device buffers and DMA sources live through the
// separate device completion boundary.
class BoundLaunch {
public:
    template <class Work>
    [[nodiscard]] static BoundLaunch bind(Work& work) noexcept {
        return BoundLaunch{std::addressof(work), [](void* context) { (*static_cast<Work*>(context))(); }};
    }

    void operator()() const { launch_(context_); }

private:
    BoundLaunch(void* context, void (*launch)(void*)) : context_(context), launch_(launch) {}
    void* context_;
    void (*launch_)(void*);
};

template <std::size_t N>
using BoundLaunchArray = std::array<BoundLaunch, N>;

template <class... Work>
[[nodiscard]] BoundLaunchArray<sizeof...(Work)> bind_launches(Work&... work) noexcept {
    return {BoundLaunch::bind(work)...};
}

// One serial owner, one launch thread and one in-flight step. Commands issue
// stream work only. A transport dependency must be encoded in that work.
// The owner can wait for submission at the result boundary before reading or
// reusing inputs. A failed launch may have queued a prefix, so it propagates
// and the owner must apply its ordinary drain or poison policy.
class RunAheadSubmitter {
public:
    RunAheadSubmitter();
    ~RunAheadSubmitter();
    RunAheadSubmitter(const RunAheadSubmitter&) = delete;
    RunAheadSubmitter& operator=(const RunAheadSubmitter&) = delete;

    void submit(std::span<const BoundLaunch> launches);
    void retire();

    template <class... Work>
    void submit_and_retire(Work&... work) {
        const auto launches = bind_launches(work...);
        submit(launches);
        retire();
    }

private:
    void run();

    std::binary_semaphore ready_{0};
    std::binary_semaphore retired_{0};
    std::span<const BoundLaunch> launches_;
    std::exception_ptr failure_;
    bool busy_ = false;
    bool stopping_ = false;
    std::thread thread_;
};

}  // namespace strix::exec

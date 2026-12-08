#pragma once

#include "strix/serve/engine.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace strix::serve {

struct ServeCapacity {
    std::uint64_t slots_total = 0, slots_busy = 0;
    // Unknown is null, never an invented amount of allocatable KV memory.
    std::optional<std::uint64_t> kv_bytes_free;
    std::uint64_t queue_depth = 0;
};

// Reports only the KV allocations of usable, materialized slots. Lazy growth is not a KV credit.
[[nodiscard]] inline ServeCapacity fixed_slot_capacity(std::uint64_t slots, std::uint64_t running,
    std::uint64_t queued, std::optional<std::uint64_t> kv_bytes_per_slot) {
    ServeCapacity capacity{slots, running, std::nullopt, queued};
    const auto idle = slots > running ? slots - running : 0U;
    if (kv_bytes_per_slot && (idle == 0U || *kv_bytes_per_slot <= UINT64_MAX / idle))
        capacity.kv_bytes_free = idle * *kv_bytes_per_slot;
    return capacity;
}

// Bind Plan::to_json() and Plan::hash() without depending on deployment resolver types.
// Install before serving; callbacks must be safe on concurrent HTTP threads.
struct DeploymentCallbacks {
    std::function<std::string()> deployment_json;
    std::function<std::string()> deployment_id;
    std::function<ServeCapacity()> capacity_provider;
    // Identity of what a request executes (pack, tier, numerical profile, levers). A replica router admits only
    // workers with equal values, so a request returns the same tokens whichever replica serves it.
    std::function<std::string()> execution_identity;
};

// Keep direct backend requests in the same drain accounting without changing generation counters.
class QueueExternalWork {
public:
    explicit QueueExternalWork(GenerationQueue& queue) : queue_(queue.try_begin_external_work() ? &queue : nullptr) {}
    ~QueueExternalWork() { if (queue_) queue_->finish_external_work(); }
    explicit operator bool() const { return queue_ != nullptr; }
    QueueExternalWork(const QueueExternalWork&) = delete;
    QueueExternalWork& operator=(const QueueExternalWork&) = delete;
private:
    GenerationQueue* queue_;
};

void deployment_health(Json& health, const DeploymentCallbacks& callbacks);
void deployment_status(Json& status, const DeploymentCallbacks& callbacks,
    const GenerationQueue& queue, std::uint64_t slots_total);
// Call after the server's authorization check. Does not terminate or cancel running work.
bool handle_deployment_route(const HttpRequest& request, HttpResponseWriter& response,
    GenerationQueue& queue, const DeploymentCallbacks& callbacks,
    const std::function<void()>& on_drain = {});

} // namespace strix::serve

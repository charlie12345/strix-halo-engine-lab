#pragma once

// Placement policy for N independent engine replicas (one full engine per node). Pure host: descriptors in, replica
// index out. No sockets, no engine types. A front end fills ReplicaState from each replica's status route and calls
// place() / first_token() / finished() around every forwarded request.

#include "strix/serve/deployment.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve {

struct ReplicaState {
    ServeCapacity capacity;
    bool healthy = false;
    double ewma_ms_per_token = 0; // 0 = unknown
    std::string worker_instance_id{}; // empty for a legacy status response
    // Pack, tier, numerical and lever identity of the worker's execution; empty for a worker that does not publish it.
    // Two replicas with different values can return different tokens for the same request.
    std::string execution_identity{};
    // The router's own in-flight count to this replica when the status above was probed (the larger of the counts
    // before and after the probe), set by a front end that probes through the router. Then the reported load counts
    // only work the router did not place (reported minus this, at least 0) and the router's own requests are counted
    // live, so a request that finished after the probe no longer weighs on the replica until the next sweep.
    // Unset: the reported load and the router's count are combined by their maximum (the previous rule).
    std::optional<std::uint64_t> routed_at_probe{};
    double ewma_prefill_ms_per_ktok = 0; // time to first token per 1000 prompt tokens; 0 = unknown
    // Published by the worker in its status capacity (`kv_bytes_per_token`, `kv_bytes_total`); 0 = not published.
    std::uint64_t kv_bytes_per_token = 0;
    std::uint64_t kv_bytes_total = 0;
};

struct RouteRequest {
    std::string_view session_key;   // named session / conversation id; empty = none
    std::string_view prompt_bytes;  // rendered messages, for prefix affinity
    std::uint64_t estimated_tokens = 0;  // prompt plus requested output
    // Explicit landing credit. Zero preserves ordinary independent routing.
    std::uint64_t kv_bytes_required = 0;
    // The prompt part of estimated_tokens (the prefill phase). Zero: the whole estimate is priced as prefill.
    std::uint64_t prompt_tokens = 0;
};

inline constexpr std::size_t kNoReplica = static_cast<std::size_t>(-1);

// Why place() chose a replica; reported by front ends, not used by the policy. `saturated` accompanies kNoReplica:
// a healthy replica exists but every one is at its slot cap (or its KV is held by requests this router placed), so
// the request may wait for a completion instead of being refused.
enum class RouteReason : std::uint8_t { none, session, prefix, load, saturated };
[[nodiscard]] std::string_view route_reason_name(RouteReason reason) noexcept;

// The work-aware policy (the front end's default). Every value is a policy constant, not a device measurement: the
// speeds it prices come from the estimators fed by first_token() / finished().
struct ReplicaRouterOptions {
    std::size_t affinity_entries = 4096;
    std::size_t block_bytes = 1024;
    // Price placement in milliseconds from two ledgers per replica (prompt tokens still in prefill, requests holding
    // a decode slot) and the two speed estimators. Off: count requests (the previous rule).
    bool work_aware = true;
    bool prefer_capacity = false;
    // A replica with nothing in flight takes a request from a busy replica that holds its prefix, unless the matched
    // prefix is at least guard_min_prefix_tokens and the busy replica is still cheaper by guard_cost_ratio.
    bool idle_peer_guard = true;
    // Never place more requests on a replica than its slots_total.
    bool slot_cap = true;
    std::uint64_t guard_min_prefix_tokens = 4096;
    double guard_cost_ratio = 0.85;
    double cohort_dilation = 0.045;   // marginal decode slowdown per request already in the replica's cohort
    double ewma_alpha = 0.15;
    double speed_tie = 0.03;          // estimators within this fraction of the fastest count as equal
    std::uint64_t default_generation_tokens = 256;  // output estimate of a request that names no limit
};

// Policy order:
//  1. a named session goes to the replica that holds it (while that replica is healthy);
//  2. the replica with the longest matching chain of prompt block hashes, unless its load exceeds the least loaded
//     healthy replica by more than one request (and, with the idle-peer guard, unless another replica is idle);
//  3. least load. Counting policy: then more reported KV and slots when prefer_capacity is enabled, then lower
//     ewma_ms_per_token, then lower index. Work-aware policy: lowest expected milliseconds
//       J(r) = (prefill_inflight[r] + (1 - prefix_fraction[r]) * prompt) * prefill_ms_per_ktok[r] / 1000
//            + (1 + cohort_dilation * decode_slots[r]) * output * ms_per_token[r]
//     then (prefer_capacity) the higher 5 % bucket of free KV and more slots, then a round-robin cursor.
// Load = max(slots_busy + queue_depth as reported, requests this router placed there and has not finished): the
// second term covers placements made between two status reads.
// Unhealthy replicas are never chosen; with none healthy place() returns kNoReplica and records nothing.
// Thread-safe. Memory is fixed at construction (two direct-mapped tables of affinity_entries slots).
class ReplicaRouter {
public:
    static constexpr std::size_t kMaxReplicas = 64;
    // The counting policy: no guard, no slot cap, token sums when work_aware.
    explicit ReplicaRouter(std::size_t replicas, std::size_t affinity_entries = 4096, std::size_t block_bytes = 1024,
        bool work_aware = false, bool prefer_capacity = false);
    ReplicaRouter(std::size_t replicas, const ReplicaRouterOptions& options);

    // Returns the replica index, or kNoReplica. states.size() must equal replicas().
    std::size_t place(const RouteRequest& request, std::span<const ReplicaState> states);
    // As place(), never choosing a replica whose bit is set in `excluded` (a replica that just refused a connection).
    std::size_t place(const RouteRequest& request, std::span<const ReplicaState> states, std::uint64_t excluded);

    // The placed request produced its first output: its prompt leaves the prefill ledger and (ttft_ms > 0) the
    // replica's prefill estimator takes the sample. At most once per placement.
    void first_token(std::size_t replica, const RouteRequest& request, double ttft_ms = 0) noexcept;
    struct Completion {
        bool first_token_seen = false;  // first_token() was called for this placement
        double decode_ms = 0;           // first output to last output
        std::uint64_t tokens = 0;       // outputs counted in that span; fewer than two give no sample
    };
    void finished(std::size_t replica, const RouteRequest& request) noexcept;
    void finished(std::size_t replica, const RouteRequest& request, const Completion& completion) noexcept;

    // A replica restarted or went away: drop the sessions, prefix chains and speed estimates recorded for it.
    void forget(std::size_t replica) noexcept;

    [[nodiscard]] std::size_t replicas() const noexcept { return inflight_.size(); }
    // Requests placed and not finished (each holds one decode slot from placement to completion).
    [[nodiscard]] std::uint64_t inflight(std::size_t replica) const noexcept;
    [[nodiscard]] std::uint64_t decode_slots_inflight(std::size_t replica) const noexcept { return inflight(replica); }
    // Prompt tokens placed whose first output has not arrived (work-aware policy; the token sum otherwise).
    [[nodiscard]] std::uint64_t prefill_tokens_inflight(std::size_t replica) const noexcept;
    [[nodiscard]] double ewma_ms_per_token(std::size_t replica) const noexcept;
    [[nodiscard]] double ewma_prefill_ms_per_ktok(std::size_t replica) const noexcept;
    [[nodiscard]] RouteReason last_reason() const noexcept;
    // Number of leading full prompt blocks recorded for `replica` (test and status aid).
    [[nodiscard]] std::size_t matching_blocks(std::string_view prompt_bytes, std::size_t replica) const noexcept;

private:
    struct Session { std::uint64_t key = 0; std::uint32_t replica_plus_one = 0; };
    struct Chain { std::uint64_t key = 0; std::uint64_t mask = 0; };
    template<class F> void for_each_block(std::string_view prompt, F&& visit) const;
    void sample(double& estimate, double value) const noexcept;

    mutable std::mutex mutex_;
    ReplicaRouterOptions options_;
    bool priced_ = false;   // millisecond objective; false keeps the counting policy bit for bit
    std::vector<std::uint64_t> inflight_;
    std::vector<std::uint64_t> inflight_tokens_;  // allocated only for work-aware placement
    std::vector<std::uint64_t> reserved_kv_bytes_;
    std::vector<double> ewma_decode_, ewma_prefill_;
    std::vector<Session> sessions_;
    std::vector<Chain> chains_;
    std::size_t cursor_ = 0;
    RouteReason last_reason_ = RouteReason::none;
};

// Bounded wait for a slot. A request that place() answered `saturated` parks its thread here; a completion calls
// wake() and the waiters try again in order: fewest prompt tokens first, where every waited millisecond counts as
// `aging_tokens_per_ms` fewer tokens, so a long prompt is overtaken only for a bounded time. A waiter whose try fails
// passes its turn for that wake, so one request bound to a full replica does not hold the others back.
class AdmissionQueue {
public:
    enum class Try : std::uint8_t { placed, saturated, unplaceable };
    enum class Result : std::uint8_t { admitted, full, timeout, cancelled, unplaceable };

    explicit AdmissionQueue(double aging_tokens_per_ms = 8.0) : aging_(aging_tokens_per_ms) {}

    // Blocks until attempt() returns placed (admitted) or unplaceable, `timeout` passes, cancelled() turns true
    // (polled every `poll`) or `max_queued` requests are already waiting (full, attempt never called).
    template<class Attempt, class Cancelled>
    Result wait(std::uint64_t prompt_tokens, std::size_t max_queued, std::chrono::milliseconds timeout,
        Attempt&& attempt, Cancelled&& cancelled, std::chrono::milliseconds poll = std::chrono::milliseconds(50)) {
        const auto start = std::chrono::steady_clock::now();
        std::unique_lock lock(mutex_);
        if (waiters_.size() >= max_queued) return Result::full;
        Waiter self{static_cast<double>(prompt_tokens) +
                        std::chrono::duration<double, std::milli>(start - origin_).count() * aging_,
                    ++sequence_, 0U};
        waiters_.push_back(&self);
        const auto leave = [&] {
            std::erase(waiters_, &self);
            cv_.notify_all();
        };
        for (;;) {
            if (next() == &self) {
                // One attempt at a time: while the first waiter in order tries, no later one may take its slot.
                self.tried = epoch_;
                attempting_ = true;
                lock.unlock();
                Try outcome;
                try { outcome = attempt(); } catch (...) { lock.lock(); attempting_ = false; leave(); throw; }
                lock.lock();
                attempting_ = false;
                if (outcome != Try::saturated) {
                    leave();
                    return outcome == Try::placed ? Result::admitted : Result::unplaceable;
                }
                cv_.notify_all();   // the next waiter of this wake takes its turn
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - start >= timeout) { leave(); return Result::timeout; }
            lock.unlock();
            const bool gone = cancelled();
            lock.lock();
            if (gone) { leave(); return Result::cancelled; }
            if (next() == &self) continue;
            cv_.wait_for(lock, std::min<std::chrono::steady_clock::duration>(poll, timeout - (now - start)));
        }
    }

    // Capacity may have changed (a completion, a status sweep): every waiter may try once more.
    void wake() noexcept {
        { const std::lock_guard lock(mutex_); ++epoch_; }
        cv_.notify_all();
    }
    [[nodiscard]] std::size_t queued() const noexcept {
        const std::lock_guard lock(mutex_);
        return waiters_.size();
    }

private:
    struct Waiter { double key; std::uint64_t sequence, tried; };
    // The first waiter in order that has not tried since the last wake; none while an attempt is running.
    [[nodiscard]] const Waiter* next() const noexcept {
        if (attempting_) return nullptr;
        const Waiter* best = nullptr;
        for (const auto* w : waiters_)
            if (w->tried < epoch_ && (!best || w->key < best->key || (w->key == best->key && w->sequence < best->sequence)))
                best = w;
        return best;
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Waiter*> waiters_;
    std::chrono::steady_clock::time_point origin_ = std::chrono::steady_clock::now();
    double aging_;
    std::uint64_t epoch_ = 1, sequence_ = 0;
    bool attempting_ = false;
};

// ReplicaState from the body of a replica's status route (`capacity` object of deployment_status, `state`).
// healthy = the body parses, carries a capacity with slots_total > 0 and the state is neither failed nor draining.
// nullopt when the body is not a JSON object.
[[nodiscard]] std::optional<ReplicaState> replica_state_from_status(std::string_view status_json);

// The routing view of one API request. `storage` owns the bytes the returned views point into.
struct RouteKeyStorage { std::string session, prompt; };
[[nodiscard]] RouteRequest route_request_from_http(std::string_view path, std::string_view session_header,
    std::string_view body, RouteKeyStorage& storage);

} // namespace strix::serve

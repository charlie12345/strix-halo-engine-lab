#pragma once

// Front end glue of the two-replica router: reads each replica's status route, asks ReplicaRouter where a request
// goes and passes the request and its response through unchanged. Model-agnostic: it never parses a response body
// (it times it and counts its event boundaries).

#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/replica_router.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve {

struct ReplicaEndpoint {
    std::string host;
    std::uint16_t port = 0;
};
// "host:port" or "http://host:port[/]". URI IPv6 zones use "%25"; bare socket hosts use "%".
[[nodiscard]] std::optional<ReplicaEndpoint> parse_replica_endpoint(std::string_view text);
// Reject unresolved endpoints and overlaps between their resolved TCP destinations.
void require_distinct_replicas(const std::vector<ReplicaEndpoint>& replicas);

struct ReplicaProxyConfig {
    std::vector<ReplicaEndpoint> replicas;
    std::string status_target = "/api/status";
    int connect_timeout_ms = 2000;
    int status_timeout_ms = 2000;
    // Longest silence accepted from a replica on a forwarded request. 0 = no limit.
    int idle_timeout_ms = 0;
    std::size_t affinity_entries = 4096;
    std::size_t block_bytes = 1024;
    // Price placement in milliseconds from the prefill and decode ledgers and the live speed estimators.
    // false = count requests (the previous rule).
    bool work_aware = true;
    bool pair = false;  // use the pair capacity tie-break and report the active serving form
    // KV bytes reserved per estimated token at placement. 0 = the value the workers publish in their status
    // capacity (`kv_bytes_per_token`); with neither, no KV is reserved.
    std::uint64_t kv_bytes_per_token = 0;
    bool idle_peer_guard = true;  // an idle replica takes a request from a busy replica that holds its prefix
    bool slot_cap = true;         // never forward more requests to a worker than its slots_total
    // Requests that may wait for a slot when every worker is at its cap. kAutoMaxQueued = four times the healthy
    // workers' slots; 0 = no queue (a saturated placement is answered 503 at once).
    static constexpr std::size_t kAutoMaxQueued = static_cast<std::size_t>(-1);
    std::size_t max_queued = kAutoMaxQueued;
    int queue_timeout_ms = 30000;      // longest wait for a slot; then 503 with Retry-After
    double queue_aging_tokens_per_ms = 8.0;  // shortest prompt first; each waited ms counts as this many fewer tokens
};

class ReplicaProxy {
public:
    explicit ReplicaProxy(ReplicaProxyConfig config);

    // Before serving a policy-validated placement, verify a distinct worker instance per endpoint and
    // pin the socket address that reported it. Throws if any endpoint cannot establish its own identity.
    void admit_distinct_workers();

    // Reads every replica's status route once (blocking, at most status_timeout_ms each). A replica that stops
    // answering, or reports failed/draining, is skipped until a later refresh sees it healthy again; a replica that
    // was healthy and is not any more loses its recorded sessions and prefixes (it may have restarted).
    void refresh();

    // HttpHandler body. Routes owned by the router: GET /router/status, GET /health and /v1/health.
    // Everything else is forwarded to one replica. With every worker at its slot cap the request waits for a
    // completion (bounded by max_queued and queue_timeout_ms, then 503 with Retry-After). A request is sent again to
    // another replica only when no byte of it left this host (connection refused); after that a failure is answered
    // with 502, never with a second attempt. The first streamed bytes of a response move its request from the
    // router's prefill ledger to decode and feed the time-to-first-token estimator; a completed stream feeds the
    // per-token estimator (SSE events are counted, never read).
    void handle(const HttpRequest& request, HttpResponseWriter& response);

    [[nodiscard]] std::vector<ReplicaState> states() const;
    [[nodiscard]] Json status() const;

private:
    struct Counters { std::uint64_t forwarded = 0, failed = 0, by_session = 0, by_prefix = 0, by_load = 0, refused = 0, unverified = 0; };
    struct Placed {
        std::size_t replica = kNoReplica;
        std::uint64_t generation = 0;
        RouteReason reason = RouteReason::none;
        std::string expect_worker;
    };
    void forward(const HttpRequest& request, HttpResponseWriter& response);
    Placed place(const RouteRequest& route, std::uint64_t excluded);
    [[nodiscard]] std::uint64_t kv_bytes_per_token() const;  // caller holds mutex_
    ReplicaState probe(std::size_t replica, const std::string& connect_host) const;

    ReplicaProxyConfig config_;
    ReplicaRouter router_;
    mutable std::mutex mutex_;
    std::vector<std::string> connect_hosts_; // populated once by policy admission, before serving
    std::string admitted_execution_;         // the workers' common execution_identity (empty: not published)
    std::vector<ReplicaState> states_;
    std::vector<std::uint64_t> generations_; // advances when a slot's worker or availability changes
    std::vector<Counters> counters_;
    AdmissionQueue queue_;
    std::atomic<std::uint64_t> retried_{0}, unplaced_{0}, queued_total_{0}, queue_timeouts_{0}, queue_rejected_{0};
};

} // namespace strix::serve

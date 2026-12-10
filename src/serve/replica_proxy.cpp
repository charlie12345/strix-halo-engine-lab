#include "strix/serve/replica_proxy.hpp"

#include "strix/serve/deployment.hpp"
#include "strix/serve/http_client.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <set>
#include <stdexcept>

namespace strix::serve {
namespace {

// Headers that describe one connection, not the message: never copied across the proxy.
bool hop_by_hop(std::string_view name) {
    static constexpr std::array<std::string_view, 10> names{"host", "connection", "content-length",
        "transfer-encoding", "keep-alive", "proxy-connection", "te", "upgrade", "expect", "trailer"};
    for (const auto n : names) if (n == name) return true;
    return false;
}

std::string error_body(std::string_view type, std::string_view message) {
    Json detail = Json::object();
    detail.set("type", Json(type));
    detail.set("message", Json(message));
    Json out = Json::object();
    out.set("error", std::move(detail));
    return out.dump();
}

// Decode the URI spelling once, before the socket host is used for either resolution or dialing.
std::optional<std::string> decode_uri_zone(std::string_view zone) {
    if (zone.empty()) return std::nullopt;
    constexpr std::string_view unreserved =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";
    std::string out;
    for (std::size_t i = 0; i < zone.size(); ++i) {
        if (zone[i] != '%') {
            if (unreserved.find(zone[i]) == std::string_view::npos) return std::nullopt;
            out += zone[i];
            continue;
        }
        if (zone.size() - i < 3) return std::nullopt;
        unsigned value = 0;
        const auto* first = zone.data() + i + 1;
        const auto parsed = std::from_chars(first, first + 2, value, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != first + 2 || value <= 32 || value == 127)
            return std::nullopt;
        const auto ch = static_cast<char>(value);
        if (std::string_view("/:[]").find(ch) != std::string_view::npos) return std::nullopt;
        out += ch;
        i += 2;
    }
    return out;
}

std::string replica_label(const ReplicaEndpoint& replica) {
    return "--replica " + replica.host + ":" + std::to_string(replica.port);
}

} // namespace

std::optional<ReplicaEndpoint> parse_replica_endpoint(std::string_view text) {
    constexpr std::string_view scheme = "http://";
    const bool uri = text.starts_with(scheme);
    if (uri) text.remove_prefix(scheme.size());
    while (!text.empty() && text.back() == '/') text.remove_suffix(1);
    const auto colon = text.rfind(':');
    if (colon == std::string_view::npos || colon == 0 || colon + 1 == text.size()) return std::nullopt;
    const auto digits = text.substr(colon + 1);
    unsigned port = 0;
    const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), port);
    if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() || port == 0 || port > 65535)
        return std::nullopt;
    auto host = text.substr(0, colon);
    if (host.find_first_of("/ \t\r\n") != std::string_view::npos || host.find('\0') != std::string_view::npos)
        return std::nullopt;
    const bool bracketed = host.size() > 2 && host.front() == '[' && host.back() == ']';
    if (bracketed) host = host.substr(1, host.size() - 2);
    if (host.find_first_of("[]") != std::string_view::npos) return std::nullopt;
    if (const auto zone = host.find('%'); uri && zone != std::string_view::npos) {
        if (!bracketed || host.find(':') >= zone || !host.substr(zone).starts_with("%25")) return std::nullopt;
        const auto decoded = decode_uri_zone(host.substr(zone + 3));
        if (!decoded) return std::nullopt;
        return ReplicaEndpoint{std::string(host.substr(0, zone + 1)) + *decoded, static_cast<std::uint16_t>(port)};
    }
    return ReplicaEndpoint{std::string(host), static_cast<std::uint16_t>(port)};
}

namespace {

std::vector<std::vector<std::string>> distinct_replica_hosts(const std::vector<ReplicaEndpoint>& replicas) {
    std::set<std::pair<std::string, std::uint16_t>> seen;
    std::vector<std::vector<std::string>> resolved;
    for (const auto& replica : replicas) {
        auto hosts = resolve_http_hosts(replica.host, replica.port);
        if (hosts.empty()) throw std::invalid_argument(replica_label(replica) + " cannot be resolved");
        for (const auto& host : hosts)
            if (!seen.emplace(host, replica.port).second)
                throw std::invalid_argument(replica_label(replica) +
                    " resolves to a repeated socket address; each replica must be a distinct worker");
        resolved.push_back(std::move(hosts));
    }
    return resolved;
}

} // namespace

void require_distinct_replicas(const std::vector<ReplicaEndpoint>& replicas) {
    (void)distinct_replica_hosts(replicas);
}

namespace {

ReplicaRouterOptions router_options(const ReplicaProxyConfig& config) {
    ReplicaRouterOptions options;
    options.affinity_entries = config.affinity_entries;
    options.block_bytes = config.block_bytes;
    options.work = config.work;
    options.prefer_capacity = config.pair;
    options.idle_peer_guard = config.idle_peer_guard;
    options.slot_cap = config.slot_cap;
    options.guard_min_prefix_tokens = config.guard_min_prefix_tokens;
    options.guard_cost_ratio = config.guard_cost_ratio;
    options.cohort_dilation = config.cohort_dilation;
    options.estimator_warmup_samples = config.estimator_warmup_samples;
    options.estimator_stale_placements = config.estimator_stale_placements;
    return options;
}

// Requests that run a generation on the worker and so occupy one of its slots. Everything else the proxy forwards
// (model list, capabilities, cache statistics, tokenize, session commands and deletes) is a control request.
bool generation_route(const HttpRequest& request) {
    if (request.method != "POST") return false;
    const std::string_view path = request.path;
    return path == "/v1/chat/completions" || path == "/v1/completions" || path == "/v1/responses" ||
           path == "/v1/messages" || path == "/api/chat" || path == "/api/generate" ||
           (path.starts_with("/v1/sessions/") && path.ends_with("/generate"));
}

// True for the payload of an unnamed SSE event that carries generated output: a chat or text completion chunk with
// a non-empty `choices[].delta.content` / `reasoning_content` / `reasoning` / `tool_calls` or `choices[].text`.
// The chunk a worker sends before prefill ends (role only, empty text, receipt only), the terminal chunk (finish
// reason, usage) and `[DONE]` are not output.
bool completion_chunk_has_output(std::string_view data) {
    if (data.find("\"choices\"") == std::string_view::npos) return false;
    Json chunk;
    try { chunk = parse_json(data); } catch (const std::exception&) { return false; }
    if (!chunk.is_object()) return false;
    const Json* choices = chunk.find("choices");
    if (!choices || !choices->is_array()) return false;
    const auto text = [](const Json& object, const char* key) {
        const Json* value = object.find(key);
        return value && value->is_string() && !value->as_string().empty();
    };
    for (const auto& choice : choices->as_array()) {
        if (!choice.is_object()) continue;
        if (text(choice, "text")) return true;
        const Json* delta = choice.find("delta");
        if (!delta || !delta->is_object()) continue;
        if (text(*delta, "content") || text(*delta, "reasoning_content") || text(*delta, "reasoning")) return true;
        const Json* calls = delta->find("tool_calls");
        if (calls && calls->is_array() && !calls->as_array().empty()) return true;
    }
    return false;
}

// Token events of an SSE body delivered in arbitrary pieces. A token event is an event that carries generated
// output: an event named `*.delta` or `content_block_delta` (the Responses and Messages streams), or an unnamed
// event whose data is a completion chunk with output (above). Not token events: comment frames (`: progress {...}`,
// `: keepalive`), which a worker writes during prefill; the events it sends right after the headers
// (`response.created`, `response.in_progress`, `message_start`, an empty first chunk); block and item framing;
// `[DONE]`. A frame larger than kMaxFrameBytes is passed through like every other byte and not classified.
class SseTokenEvents {
public:
    static constexpr std::size_t kMaxFrameBytes = std::size_t{1} << 20U;
    // Feeds one piece of the body; returns the token events it completed.
    std::uint64_t feed(std::string_view piece) {
        std::uint64_t completed = 0;
        for (const char c : piece) {
            if (c != '\n') {
                if (line_.size() < kMaxFrameBytes) line_ += c; else oversized_ = true;
                continue;
            }
            if (!line_.empty() && line_.back() == '\r') line_.pop_back();
            if (line_.empty()) completed += dispatch() ? 1U : 0U;
            else field(line_);
            line_.clear();
        }
        tokens_ += completed;
        return completed;
    }
    [[nodiscard]] std::uint64_t tokens() const noexcept { return tokens_; }

private:
    void field(std::string_view line) {
        if (line.front() == ':') return;   // comment
        const auto colon = line.find(':');
        const auto name = line.substr(0, colon);
        auto value = colon == std::string_view::npos ? std::string_view{} : line.substr(colon + 1U);
        if (value.starts_with(' ')) value.remove_prefix(1);
        if (name == "event") event_.assign(value);
        else if (name == "data") {
            if (data_.size() + value.size() + 1U > kMaxFrameBytes) { oversized_ = true; return; }
            if (has_data_) data_ += '\n';
            data_ += value;
            has_data_ = true;
        }
    }
    // End of one frame. A frame without a data field (comments only, a bare event name) is not an event.
    bool dispatch() {
        const bool classified = has_data_ && !oversized_;
        bool token = false;
        if (classified && data_ != "[DONE]")
            token = event_.empty() ? completion_chunk_has_output(data_)
                                   : std::string_view(event_).ends_with(".delta") || event_ == "content_block_delta";
        event_.clear();
        data_.clear();
        has_data_ = oversized_ = false;
        return token;
    }

    std::string line_, event_, data_;
    bool has_data_ = false, oversized_ = false;
    std::uint64_t tokens_ = 0;
};

} // namespace

ReplicaProxy::ReplicaProxy(ReplicaProxyConfig config)
    : config_(std::move(config)), router_(config_.replicas.size(), router_options(config_)),
      states_(config_.replicas.size()), generations_(config_.replicas.size()), counters_(config_.replicas.size()),
      queue_(config_.queue_aging_tokens_per_ms) {}

void ReplicaProxy::capacity_changed() {
    queue_.wake();
}

ReplicaState ReplicaProxy::probe(std::size_t replica, const std::string& connect_host) const {
    HttpClientRequest request;
    request.host = config_.replicas[replica].host;
    request.port = config_.replicas[replica].port;
    request.connect_host = connect_host;
    request.target = config_.status_target;
    request.connect_timeout_ms = config_.connect_timeout_ms;
    request.idle_timeout_ms = config_.status_timeout_ms;
    std::string body;
    const auto result = http_fetch(request, body);
    if (result.ok && result.head.status == 200)
        if (auto parsed = replica_state_from_status(body)) return std::move(*parsed);
    return {};
}

void ReplicaProxy::admit_distinct_workers() {
    const auto resolved = distinct_replica_hosts(config_.replicas);
    std::set<std::string> instances;
    std::vector<std::string> connect_hosts;
    std::vector<ReplicaState> states;
    for (std::size_t r = 0; r < resolved.size(); ++r) {
        for (const auto& host : resolved[r]) {
            auto state = probe(r, host);
            if (state.worker_instance_id.empty()) continue;
            if (!instances.insert(state.worker_instance_id).second)
                throw std::invalid_argument(replica_label(config_.replicas[r]) + " worker instance is already configured");
            connect_hosts.push_back(host);
            states.push_back(std::move(state));
            break;
        }
        if (states.size() != r + 1)
            throw std::invalid_argument(replica_label(config_.replicas[r]) + " did not report worker_instance_id");
    }
    // One execution per placement: a request must return the same tokens whichever worker serves it. A pair launch
    // requires the identity; otherwise it is required as soon as one worker publishes it.
    const bool published = std::any_of(states.begin(), states.end(),
        [](const ReplicaState& state) { return !state.execution_identity.empty(); });
    std::string execution;
    if (published || config_.pair) {
        for (std::size_t r = 0; r < states.size(); ++r) {
            if (states[r].execution_identity.empty())
                throw std::invalid_argument(replica_label(config_.replicas[r]) + " did not report execution_identity");
            if (states[r].execution_identity != states.front().execution_identity)
                throw std::invalid_argument(replica_label(config_.replicas[r]) +
                    " executes a different pack, tier, numerical profile or lever set than " +
                    replica_label(config_.replicas.front()) + " (execution_identity differs)");
        }
        execution = states.front().execution_identity;
    }
    admitted_execution_ = std::move(execution);
    connect_hosts_ = std::move(connect_hosts);
    states_ = std::move(states);
}

void ReplicaProxy::refresh() {
    const bool pinned = !connect_hosts_.empty();
    if (!pinned) {
        for (std::size_t r = 0; r < config_.replicas.size(); ++r) {
            const auto routed_before = router_.inflight(r);
            auto next = probe(r, {});
            next.routed_at_probe = std::max(routed_before, router_.inflight(r));
            const std::lock_guard lock(mutex_);
            const bool replaced = states_[r].worker_instance_id != next.worker_instance_id;
            if ((states_[r].healthy && !next.healthy) || replaced) router_.forget(r);
            if (states_[r].healthy != next.healthy || replaced)
                ++generations_[r];
            next.ewma_ms_per_token = router_.ewma_ms_per_token(r);
            next.ewma_prefill_ms_per_ktok = router_.ewma_prefill_ms_per_ktok(r);
            states_[r] = std::move(next);
            // Published and announced under one lock: no arrival places on the new state before the queue's turn.
            capacity_changed();
        }
        return;
    }

    std::vector<ReplicaState> next;
    for (std::size_t r = 0; r < connect_hosts_.size(); ++r) {
        const auto routed_before = router_.inflight(r);
        next.push_back(probe(r, connect_hosts_[r]));
        next.back().routed_at_probe = std::max(routed_before, router_.inflight(r));
    }

    // Publish one sweep together so a changed identity cannot temporarily add a duplicate load slot.
    const std::lock_guard lock(mutex_);
    for (std::size_t r = 0; r < next.size(); ++r) {
        auto& state = next[r];
        const auto& id = state.worker_instance_id;
        if (id.empty() || std::count_if(next.begin(), next.end(), [&](const ReplicaState& peer) {
                return peer.worker_instance_id == id;
            }) > 1)
            state.healthy = false;
        // A replaced worker is routable only with the admitted execution (same pack, tier, numerics, levers).
        if (!admitted_execution_.empty() && state.execution_identity != admitted_execution_) state.healthy = false;
        const bool replaced = states_[r].worker_instance_id != id;
        if ((states_[r].healthy && !state.healthy) || replaced) router_.forget(r);
        if (states_[r].healthy != state.healthy || replaced) ++generations_[r];
        state.ewma_ms_per_token = router_.ewma_ms_per_token(r);
        state.ewma_prefill_ms_per_ktok = router_.ewma_prefill_ms_per_ktok(r);
    }
    states_ = std::move(next);
    capacity_changed();
}

std::uint64_t ReplicaProxy::kv_bytes_per_token() const {
    if (config_.kv_bytes_per_token != 0U) return config_.kv_bytes_per_token;
    if (!config_.kv_from_workers) return 0;  // a published value reserves nothing until the deployment opts in
    // Workers of one admitted execution publish one layout; the largest value is the safe credit otherwise.
    std::uint64_t published = 0;
    for (const auto& state : states_) if (state.healthy) published = std::max(published, state.kv_bytes_per_token);
    return published;
}

std::vector<ReplicaState> ReplicaProxy::states() const {
    const std::lock_guard lock(mutex_);
    return states_;
}

Json ReplicaProxy::status() const {
    const std::lock_guard lock(mutex_);
    Json replicas = Json::array();
    for (std::size_t r = 0; r < states_.size(); ++r) {
        const auto& s = states_[r];
        Json capacity = Json::object();
        capacity.set("slots_total", Json(s.capacity.slots_total));
        capacity.set("slots_busy", Json(s.capacity.slots_busy));
        capacity.set("kv_bytes_free", s.capacity.kv_bytes_free ? Json(*s.capacity.kv_bytes_free) : Json());
        capacity.set("queue_depth", Json(s.capacity.queue_depth));
        Json row = Json::object();
        row.set("index", Json(static_cast<std::uint64_t>(r)));
        row.set("endpoint", Json(config_.replicas[r].host + ":" + std::to_string(config_.replicas[r].port)));
        row.set("healthy", Json(s.healthy));
        if (!s.execution_identity.empty()) row.set("execution_identity", Json(s.execution_identity));
        if (!admitted_execution_.empty() && s.execution_identity != admitted_execution_)
            row.set("refusal", Json("execution_identity differs from the admitted workers"));
        row.set("capacity", std::move(capacity));
        row.set("inflight", Json(router_.inflight(r)));
        row.set("decode_slots_inflight", Json(router_.decode_slots_inflight(r)));
        row.set("prefill_tokens_inflight", Json(router_.prefill_tokens_inflight(r)));
        row.set("ewma_ms_per_token", Json(router_.ewma_ms_per_token(r)));
        row.set("ewma_prefill_ms_per_ktok", Json(router_.ewma_prefill_ms_per_ktok(r)));
        row.set("forwarded", Json(counters_[r].forwarded));
        row.set("failed", Json(counters_[r].failed));
        row.set("refused_at_dispatch", Json(counters_[r].refused));
        row.set("unverified_at_dispatch", Json(counters_[r].unverified));
        row.set("by_session", Json(counters_[r].by_session));
        row.set("by_prefix", Json(counters_[r].by_prefix));
        row.set("by_load", Json(counters_[r].by_load));
        replicas.as_array().push_back(std::move(row));
    }
    Json out = Json::object();
    out.set("replicas", std::move(replicas));
    if (config_.pair) out.set("pair_decode", Json("replica"));
    if (!admitted_execution_.empty()) out.set("execution_identity", Json(admitted_execution_));
    out.set("retried_before_send", Json(retried_.load()));
    if (config_.work != WorkPolicy::count) out.set("work_aware", Json(true));
    out.set("work_policy", Json(std::string(work_policy_name(config_.work))));
    if (const auto kv = kv_bytes_per_token()) {
        out.set("kv_bytes_per_token", Json(kv));
        out.set("kv_bytes_per_token_source", Json(config_.kv_bytes_per_token ? "config" : "worker"));
    }
    out.set("idle_peer_guard", Json(config_.idle_peer_guard));
    out.set("slot_cap", Json(config_.slot_cap));
    out.set("cohort_dilation", Json(config_.cohort_dilation));
    // Speeds are measured on SSE generation streams only (token events); other generations give no sample.
    out.set("estimator_source", Json(config_.work == WorkPolicy::priced ? "sse-token-events" : "off"));
    out.set("unmeasured_generations", Json(unmeasured_.load()));
    out.set("queued", Json(static_cast<std::uint64_t>(queue_.queued())));
    out.set("queued_total", Json(queued_total_.load()));
    out.set("queue_timeouts", Json(queue_timeouts_.load()));
    out.set("queue_rejected", Json(queue_rejected_.load()));
    out.set("unplaced", Json(unplaced_.load()));
    return out;
}

void ReplicaProxy::handle(const HttpRequest& request, HttpResponseWriter& response) {
    if (request.method == "GET" && request.path == "/router/status") {
        response.send(200, "application/json", status().dump());
        return;
    }
    if (request.method == "GET" && (request.path == "/health" || request.path == "/v1/health")) {
        std::uint64_t healthy = 0;
        for (const auto& s : states()) healthy += s.healthy ? 1U : 0U;
        Json out = Json::object();
        out.set("status", Json(healthy ? "ok" : "unavailable"));
        out.set("replicas_healthy", Json(healthy));
        out.set("replicas_total", Json(static_cast<std::uint64_t>(config_.replicas.size())));
        response.send(healthy ? 200 : 503, "application/json", out.dump());
        return;
    }
    forward(request, response);
}

ReplicaProxy::Placed ReplicaProxy::place(const RouteRequest& route, std::uint64_t excluded,
    std::optional<std::uint64_t> turn) {
    // Selection also publishes affinity. Order both with refresh's health and affinity updates.
    const std::lock_guard lock(mutex_);
    Placed placed;
    // Capacity changes are announced to the queue under this lock (capacity_changed()). A waiter whose turn was
    // granted before the last change must not take what that change freed: the queue orders the new turn.
    if (turn && !queue_.current(*turn)) {
        placed.stale = true;
        return placed;
    }
    placed.replica = router_.place(route, states_, excluded);
    placed.reason = router_.last_reason();
    if (placed.replica != kNoReplica) {
        placed.generation = generations_[placed.replica];
        placed.expect_worker = states_[placed.replica].worker_instance_id;
    }
    return placed;
}

void ReplicaProxy::forward(const HttpRequest& request, HttpResponseWriter& response) {
    RouteKeyStorage storage;
    auto route = route_request_from_http(request.path, request.header("x-session-id"), request.body, storage);
    const bool generates_tokens = generation_route(request);
    // Only a generation occupies a worker slot: control requests are outside the cap and the admission queue.
    route.holds_slot = generates_tokens;
    // The priced policy reads the SSE framing of generation streams to time token events; nothing else does.
    const bool measured = generates_tokens && config_.work == WorkPolicy::priced;
    std::uint64_t kv_per_token = 0;
    std::size_t max_queued = config_.max_queued;
    {
        const std::lock_guard lock(mutex_);
        kv_per_token = kv_bytes_per_token();
        if (max_queued == ReplicaProxyConfig::kAutoMaxQueued) {
            std::uint64_t slots = 0;
            for (const auto& state : states_)
                if (state.healthy) slots += std::min<std::uint64_t>(state.capacity.slots_total, 1U << 20U);
            max_queued = static_cast<std::size_t>(4U * slots);
        }
    }
    if (generates_tokens && kv_per_token != 0U) {
        const auto rows = std::max<std::uint64_t>(1U, route.estimated_tokens);
        route.kv_bytes_required = rows > UINT64_MAX / kv_per_token ? UINT64_MAX : rows * kv_per_token;
    }
    std::uint64_t excluded = 0;
    for (;;) {
#ifdef STRIX_REPLICA_PROXY_TEST_PAUSE
        STRIX_REPLICA_PROXY_TEST_PAUSE(before_placement);
#endif
        // A slot-holding request joins the queue behind the requests already waiting; it never takes a freed slot
        // ahead of them. With nobody waiting it is placed directly.
        const bool behind_waiters = config_.slot_cap && route.holds_slot && queue_.queued() != 0U;
        Placed placed;
        if (behind_waiters) placed.reason = RouteReason::saturated;
        else placed = place(route, excluded);
        const char* refusal = nullptr;
        if (placed.replica == kNoReplica && placed.reason == RouteReason::saturated) {
            // Every worker is at its cap: wait for a completion instead of pushing past slots_total.
            const auto waited = queue_.wait(route.prompt_tokens, max_queued,
                std::chrono::milliseconds(std::max(config_.queue_timeout_ms, 0)), [&](std::uint64_t turn) {
                    placed = place(route, excluded, turn);
                    if (placed.stale) return AdmissionQueue::Try::stale;
                    if (placed.replica != kNoReplica) return AdmissionQueue::Try::placed;
                    return placed.reason == RouteReason::saturated ? AdmissionQueue::Try::saturated
                                                                 : AdmissionQueue::Try::unplaceable;
                }, [&] { return response.client_gone(); });
            if (waited != AdmissionQueue::Result::full) ++queued_total_;   // it entered the queue
            if (waited == AdmissionQueue::Result::cancelled) return;
            if (waited == AdmissionQueue::Result::full) { ++queue_rejected_; refusal = "every replica slot is busy and the admission queue is full"; }
            if (waited == AdmissionQueue::Result::timeout) { ++queue_timeouts_; refusal = "every replica slot stayed busy for the admission timeout"; }
        }
        const std::size_t replica = placed.replica;
        if (replica == kNoReplica) {
            ++unplaced_;
            if (!refusal) refusal = route.kv_bytes_required ? "no replica with sufficient KV capacity" : "no healthy replica";
            response.send(503, "application/json", error_body("overloaded_error", refusal), {{"Retry-After", "1"}});
            return;
        }
        const std::uint64_t generation = placed.generation;
        const RouteReason reason = placed.reason;
        const std::string& expect_worker = placed.expect_worker;
        struct Placement {
            ReplicaProxy& proxy;
            std::size_t replica;
            const RouteRequest& request;
            ReplicaRouter::Completion completion{};
            bool active = true;
            void release() noexcept {
                if (!active) return;
                active = false;
                // The slot is returned and the queue told under the lock that orders placements, so no arrival
                // can place between the two and take the slot ahead of a waiter.
                const std::lock_guard lock(proxy.mutex_);
                proxy.router_.finished(replica, request, completion);
                if (request.holds_slot) proxy.capacity_changed();
            }
            ~Placement() { release(); }
        } placement{*this, replica, route};
        HttpClientRequest out;
        out.host = config_.replicas[replica].host;
        out.port = config_.replicas[replica].port;
        if (!connect_hosts_.empty()) out.connect_host = connect_hosts_[replica];
        out.method = request.method;
        out.target = request.target.empty() ? request.path : request.target;
        out.body = request.body;
        out.connect_timeout_ms = config_.connect_timeout_ms;
        out.idle_timeout_ms = config_.idle_timeout_ms;
        for (const auto& h : request.headers)
            if (!hop_by_hop(h.first) && h.first != kExpectWorkerHeader && h.first != kExpectExecutionHeader)
                out.headers.push_back(h);
        // Dispatch-time admission: the worker that accepts this connection checks that it is the instance placed
        // here and executes the admitted identity, and refuses (409 + x-strix-refusal) before any work otherwise.
        // This covers a restart or replacement at the same socket between status sweeps.
        if (!expect_worker.empty()) out.headers.emplace_back(std::string(kExpectWorkerHeader), expect_worker);
        if (!admitted_execution_.empty()) out.headers.emplace_back(std::string(kExpectExecutionHeader), admitted_execution_);

        // Streams (SSE, or any body without a length) pass through as they arrive; a body with a Content-Length is
        // delivered whole, so the client sees the same bytes and the same framing a replica would send.
        bool started = false, streaming = false, client_lost = false, refused = false, unverified = false;
        int status = 0;
        std::string content_type, buffered;
        std::vector<std::pair<std::string, std::string>> headers;
        // Phase clock of this attempt: dispatch, first token event (the prompt left prefill), last token event.
        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point from, Clock::time_point to) {
            return std::chrono::duration<double, std::milli>(to - from).count();
        };
        const auto dispatched = Clock::now();
        Clock::time_point first_output{}, last_output{};
        bool event_stream = false;
        SseTokenEvents events;
        HttpClientSink sink;
        sink.cancelled = [&] { return response.client_gone(); };
        sink.on_head = [&](const HttpClientHead& head) {
            status = head.status;
            // The worker refused the placement before doing any work: never relay it, place the request again.
            if (head.status == 409 && head.header(kRefusalHeader) == kRefusalWorkerIdentity) {
                refused = true;
                return true;
            }
            // Participation: the placed worker names itself on the head once it verified the expectations. A worker
            // that did not (an older build at the same socket ignores the headers) is never relayed: stop reading,
            // which cancels its request, quarantine it and place the request again. Only a success answer carries
            // work (tokens); an error the worker returns before its dispatch check (authentication 401 / 403, a bad
            // request) did no work and is relayed as is, so an admitted worker's auth failure keeps its status and
            // its health.
            if (!expect_worker.empty() && head.status >= 200 && head.status < 300 &&
                head.header(kAdmittedWorkerHeader) != expect_worker) {
                unverified = true;
                return false;
            }
            content_type = head.header("content-type");
            for (const auto& h : head.headers)
                if (!hop_by_hop(h.first) && h.first != "content-type" && h.first != "cache-control"
                    && h.first != "x-accel-buffering")
                    headers.push_back(h);
            headers.emplace_back("X-Strix-Replica", std::to_string(replica));
            streaming = head.header("content-length").empty() && head.status != 204 && head.status != 304
                && request.method != "HEAD";
            if (!streaming) {
                for (const auto& h : head.headers) if (h.first == "cache-control") headers.push_back(h);
                return true;
            }
            started = true;
            event_stream = std::string_view(content_type).starts_with("text/event-stream");
            if (!response.begin_stream(status, content_type, headers)) { client_lost = true; return false; }
            return true;
        };
        sink.on_data = [&](std::string_view data) {
            if (refused || unverified) return true;
            if (!streaming) { buffered.append(data); return true; }
            // Bytes alone say nothing about the phase: a worker writes its first event and progress comments while
            // it still prefills. Only a token event moves the request from the prefill ledger to decode.
            if (measured && event_stream && status >= 200 && status < 300 && events.feed(data) != 0U) {
                last_output = Clock::now();
                if (!placement.completion.first_token_seen) {
                    first_output = last_output;
                    placement.completion.first_token_seen = true;
                    router_.first_token(replica, route, elapsed_ms(dispatched, first_output));
                }
            }
            if (!response.write(data)) { client_lost = true; return false; }
            return true;
        };
        const auto result = http_exchange(out, sink);
        // A complete SSE generation stream gives one per-event sample: first to last token event over the events
        // in between. A body that is not an SSE stream has no token boundaries and gives none.
        if (result.ok && !client_lost && placement.completion.first_token_seen) {
            placement.completion.tokens = events.tokens();
            placement.completion.decode_ms = elapsed_ms(first_output, last_output);
        }
        if (measured && result.ok && !refused && !unverified && status >= 200 && status < 300 &&
            !placement.completion.first_token_seen)
            ++unmeasured_;
        placement.release();

        if (refused || unverified) {
            // Same quarantine as a failed status probe; the next sweep re-admits the worker only with the admitted
            // execution. Nothing of this attempt reached the client, so another replica may take the request.
            {
                const std::lock_guard lock(mutex_);
                if (generations_[replica] == generation) {
                    states_[replica].healthy = false;
                    ++generations_[replica];
                    router_.forget(replica);
                }
                ++(refused ? counters_[replica].refused : counters_[replica].unverified);
            }
            excluded |= 1ULL << replica;
            ++retried_;
            continue;
        }

        if (!result.ok && !result.cancelled) {
#ifdef STRIX_REPLICA_PROXY_TEST_PAUSE
            if (!result.request_sent) STRIX_REPLICA_PROXY_TEST_PAUSE(before_connect_failure);
#endif
            {
                const std::lock_guard lock(mutex_);
                if (generations_[replica] == generation) {
                    states_[replica].healthy = false;
                    ++generations_[replica];
                    router_.forget(replica);
                    if (!result.request_sent) ++counters_[replica].failed;
                }
            }
            // A different replica can take the request only if no bytes reached this one.
            if (!result.request_sent) {
                excluded |= 1ULL << replica;
                ++retried_;
                continue;
            }
        }
        {
            const std::lock_guard lock(mutex_);
            auto& c = counters_[replica];
            ++c.forwarded;
            if (reason == RouteReason::session) ++c.by_session;
            else if (reason == RouteReason::prefix) ++c.by_prefix;
            else ++c.by_load;
            if (!result.ok && !result.cancelled) ++c.failed;
        }
        if (streaming) {
            // A stream cut by the replica ends here; the missing terminator tells the client it is incomplete.
            if (started && !client_lost) {
                if (!result.ok) throw std::runtime_error("replica stream ended before completion");
                response.end_stream();
            }
            return;
        }
        if (result.ok) response.send(status, content_type.empty() ? "application/octet-stream" : content_type, buffered, headers);
        else if (!result.cancelled && !response.client_gone())
            response.send(502, "application/json",
                error_body("api_error", "replica " + std::to_string(replica) + " failed: " + result.error),
                {{"X-Strix-Replica", std::to_string(replica)}});
        return;
    }
}

} // namespace strix::serve

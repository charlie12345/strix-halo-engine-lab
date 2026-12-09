// Loopback test of the replica front end: two fake replicas and the router, all on HttpServer, driven by the
// blocking HTTP client. Checks SSE pass-through, cancel propagation, and that a request is never sent twice.

#include "strix/serve/http_client.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/replica_proxy.hpp"

#include <atomic>
#include <barrier>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <net/if.h>
#endif
#ifdef _MSC_VER
#include <crtdbg.h>
#include <cstdlib>
#endif

namespace {
enum class ProxyPausePoint { before_placement, before_connect_failure };
struct ProxyPause {
    ProxyPausePoint point;
    std::barrier<> reached{2}, resume{2};
};
std::atomic<ProxyPause*> active_pause{nullptr};

void pause_forward(ProxyPausePoint point) {
    auto* pause = active_pause.load();
    if (pause && point == pause->point && active_pause.compare_exchange_strong(pause, nullptr)) {
        pause->reached.arrive_and_wait();
        pause->resume.arrive_and_wait();
    }
}
} // namespace

// Build the shared proxy here so the barriers don't need hooks in the serving binary.
#define STRIX_REPLICA_PROXY_TEST_PAUSE(point) pause_forward(ProxyPausePoint::point)
#include "../src/serve/replica_proxy.cpp"
#undef STRIX_REPLICA_PROXY_TEST_PAUSE

namespace {
using namespace strix::serve;
using namespace std::chrono_literals;

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

void rejects_alias(std::string_view first, std::string_view second) {
    const auto a = parse_replica_endpoint(first), b = parse_replica_endpoint(second);
    require(a && b, "alias fixture parses both endpoints");
    try { require_distinct_replicas({*a, *b}); }
    catch (const std::invalid_argument& e) {
        require(std::string_view(e.what()).find("distinct worker") != std::string_view::npos, e.what());
        return;
    }
    throw std::runtime_error("duplicate socket accepted: " + std::string(first) + " / " + std::string(second));
}

void scoped_alias() {
#ifdef __linux__
    const auto index = if_nametoindex("lo");
    require(index != 0, "loopback interface has an index");
    rejects_alias("[fe80::1%lo]:18196", "[fe80::1%" + std::to_string(index) + "]:18196");
#else
    rejects_alias("[fe80::1%1]:18196", "[fe80::1%01]:18196");
#endif
}

void scoped_uri() {
    const auto uri = parse_replica_endpoint("http://[fe80::1%25eth%30]:18196/");
    const auto bare = parse_replica_endpoint("[fe80::1%251]:18196");
    const auto uri_numeric = parse_replica_endpoint("http://[fe80::1%251]:18196");
    require(uri && uri->host == "fe80::1%eth0", "URI zone is decoded in the client dial host");
    require(bare && bare->host == "fe80::1%251" && uri_numeric && uri_numeric->host == "fe80::1%1",
        "bare numeric scope and escaped URI scope have different dial hosts");
    require(!parse_replica_endpoint("http://[fe80::1%25]:18196") &&
            !parse_replica_endpoint("http://[fe80::1%25eth%00]:18196"), "malformed URI zones are refused");
}

bool wait_until(const std::atomic<bool>& flag, std::chrono::milliseconds limit = 10s) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!flag.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(5ms);
    return flag.load();
}

void distinct_numeric_scopes() {
    const auto bare = parse_replica_endpoint("[fe80::1%251]:18196");
    const auto uri = parse_replica_endpoint("http://[fe80::1%251]:18196");
    require(bare && uri, "numeric scope endpoints parse");
    require_distinct_replicas({*bare, *uri});
}

const std::string kEventA = "data: {\"t\":\"a\"}\n\n";
const std::string kEventB = "data: {\"t\":\"b\"}\n\n";
const std::string kDone = "data: [DONE]\n\n";

// A running HttpServer on a free loopback port.
struct Served {
    explicit Served(HttpHandler handler, std::uint16_t listen_port = 0) {
        HttpServerConfig config;
        config.port = listen_port;
        server = std::make_unique<HttpServer>(config, std::move(handler));
        server->listen();
        port = server->port();
        thread = std::thread([this] { server->serve(); });
    }
    ~Served() { stop(); }
    void stop() {
        if (!server) return;
        server->stop();
        if (thread.joinable()) thread.join();
        server.reset();
    }
    std::unique_ptr<HttpServer> server;
    std::thread thread;
    std::uint16_t port = 0;
};

struct FakeReplica {
    std::string name;
    std::atomic<int> generations{0};
    std::atomic<int> busy{0};
    std::atomic<int> refusals{0};
    std::atomic<bool> release_second{false};  // set by the test once the first event reached the client
    std::atomic<bool> saw_client_gone{false};
    std::atomic<bool> draining{false};
    std::atomic<bool> legacy{false};  // an older worker build: ignores the expectation headers, never names itself
    std::atomic<const char*> worker_id{nullptr};
    std::atomic<const char*> execution{nullptr};
    std::atomic<const char*> api_key{nullptr};  // set: requests without "Bearer <key>" get 401 before the worker guard
    std::atomic<int> slots_total{4};
    std::atomic<long long> kv_free{-1};        // -1: null (unknown)
    std::atomic<long long> kv_per_token{0};    // > 0: published in the status capacity
    // POST /v1/completions: `paced_events` SSE events `pace_ms` apart; the stream stays open while `hold` is set.
    std::atomic<int> paced_events{6}, pace_ms{4};
    std::atomic<bool> hold{false};
    std::atomic<int> active{0}, peak{0};
    std::string last_auth;
    Served served;

    explicit FakeReplica(std::string id) : name(std::move(id)), served([this](const HttpRequest& q, HttpResponseWriter& r) { handle(q, r); }) {}

    void handle(const HttpRequest& q, HttpResponseWriter& r) {
        if (q.method == "GET" && q.path == "/api/status") {
            const auto* id = worker_id.load();
            r.send(200, "application/json", std::string("{\"state\":\"") + (draining ? "draining" : "ready")
                + (id ? std::string("\",\"worker_instance_id\":\"") + id : "")
                + (execution.load() ? std::string("\",\"execution_identity\":\"") + execution.load() : "")
                + "\",\"capacity\":{\"slots_total\":" + std::to_string(slots_total.load())
                + ",\"slots_busy\":" + std::to_string(busy.load())
                + ",\"kv_bytes_free\":" + (kv_free.load() < 0 ? std::string("null") : std::to_string(kv_free.load()))
                + (kv_per_token.load() > 0 ? ",\"kv_bytes_per_token\":" + std::to_string(kv_per_token.load()) : std::string())
                + ",\"queue_depth\":0}}");
            return;
        }
        if (q.method == "GET" && q.path == "/v1/models") { r.send(200, "application/json", "{\"data\":[\"" + name + "\"]}"); return; }
        // Authentication first, as api.cpp checks the key before the worker guard (no admission header on a 401).
        if (const auto* key = api_key.load(); key && q.header("authorization") != std::string("Bearer ") + key) {
            r.send(401, "application/json", "{\"error\":\"unauthorized\"}");
            return;
        }
        // The shared worker guard, as api.cpp runs it before any work route.
        const auto* id = worker_id.load();
        const auto* exec = execution.load();
        if (!legacy) {
            if (const auto why = strix::serve::dispatch_identity_refusal(q, id ? id : "", exec ? exec : ""); !why.empty()) {
                ++refusals;
                strix::serve::send_dispatch_refusal(r, why);
                return;
            }
            if (!q.header(strix::serve::kExpectWorkerHeader).empty())
                r.add_response_header(std::string(strix::serve::kAdmittedWorkerHeader), id ? id : "");
        }
        ++generations;
        last_auth = q.header("authorization");
        if (q.path == "/v1/chat/completions") {
            if (q.body.find("\"stream\":true") == std::string::npos) {
                r.send(200, "application/json", "{\"replica\":\"" + name + "\",\"echo\":" + std::to_string(q.body.size()) + "}",
                    {{"X-Request-Id", "req-" + name}});
                return;
            }
            if (!r.begin_stream(200, "text/event-stream")) return;
            (void)r.write(kEventA);
            // The second event is held back until the client has the first: a proxy that buffered would deadlock here.
            (void)wait_until(release_second);
            (void)r.write(kEventB);
            (void)r.write(kDone);
            r.end_stream();
            return;
        }
        if (q.path == "/v1/completions") {
            const int now = ++active;
            for (int seen = peak.load(); now > seen && !peak.compare_exchange_weak(seen, now);) {}
            struct Leave { std::atomic<int>& count; ~Leave() { --count; } } leave{active};
            if (!r.begin_stream(200, "text/event-stream")) return;
            for (int i = 0; i < paced_events.load(); ++i) {
                if (i != 0) std::this_thread::sleep_for(std::chrono::milliseconds(pace_ms.load()));
                if (!r.write(kEventA)) return;
            }
            const auto deadline = std::chrono::steady_clock::now() + 20s;
            while (hold.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(2ms);
            (void)r.write(kDone);
            r.end_stream();
            return;
        }
        if (q.path == "/endless") {
            if (!r.begin_stream(200, "text/event-stream")) return;
            const auto deadline = std::chrono::steady_clock::now() + 10s;
            while (std::chrono::steady_clock::now() < deadline) {
                if (!r.write(kEventA)) { saw_client_gone = true; return; }
                std::this_thread::sleep_for(10ms);
            }
            r.end_stream();
            return;
        }
        if (q.path == "/cut") {
            // A stream that dies after its first event: no terminator, no end of the chunked body.
            if (!r.begin_stream(200, "text/event-stream")) return;
            (void)r.write(kEventA);
            throw std::runtime_error("replica died mid-stream");
        }
        if (q.path == "/fail") { r.send(500, "application/json", "{\"error\":\"" + name + "\"}"); return; }
        r.send(404, "application/json", "{}");
    }
};

HttpClientRequest to(std::uint16_t port, std::string method, std::string target, std::string_view body = {}) {
    HttpClientRequest q;
    q.port = port;
    q.method = std::move(method);
    q.target = std::move(target);
    q.body = body;
    q.idle_timeout_ms = 20000;
    return q;
}

template<class Action>
HttpClientResult forward_while_paused(const HttpClientRequest& request, ProxyPausePoint point, Action action) {
    ProxyPause pause{point};
    active_pause.store(&pause);
    auto forwarded = std::async(std::launch::async, [&] {
        std::string body;
        return http_fetch(request, body);
    });
    pause.reached.arrive_and_wait();
    try { action(); }
    catch (...) { pause.resume.arrive_and_wait(); throw; }
    pause.resume.arrive_and_wait();
    return forwarded.get();
}

void quarantine_during_placement() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.block_bytes = 64;
    config.work_aware = false;   // this case pins the counting policy's lower-index tie
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

    const std::string prefix(128, 'p');
    auto q = to(front.port, "POST", "/v1/chat/completions", prefix);
    q.headers = {{"X-Session-Id", "quarantine-session"}};
    std::string body;
    const auto seed = http_fetch(q, body);
    require(seed.ok && seed.head.header("x-strix-replica") == "0", "seed both affinities on A");

    const auto blocked = forward_while_paused(q, ProxyPausePoint::before_placement, [&] {
        b.worker_id = a.worker_id.load();
        proxy.refresh();
        const auto states = proxy.states();
        require(!states[0].healthy && !states[1].healthy, "poll published duplicate quarantine");
    });
    const auto deliveries = a.generations.load() + b.generations.load();

    b.worker_id = "second";
    a.busy = 1;
    proxy.refresh();
    const auto prefix_route = http_fetch(to(front.port, "POST", q.target, prefix), body);
    q.body = "{}";
    const auto session_route = http_fetch(q, body);
    const auto prefix_replica = prefix_route.head.header("x-strix-replica");
    const auto session_replica = session_route.head.header("x-strix-replica");
    if (!blocked.ok || blocked.head.status != 503 || deliveries != 1 || !prefix_route.ok || !session_route.ok
        || prefix_replica != "1" || session_replica != "1")
        throw std::runtime_error("quarantine placement: status=" + std::to_string(blocked.head.status)
            + " deliveries=" + std::to_string(deliveries) + " recovered prefix replica=" + prefix_replica
            + " session replica=" + session_replica);
}

void late_connect_failure() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.work_aware = false;   // the first attempt must go to A (lower index)
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    std::unique_ptr<Served> recovered;
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    a.served.stop();

    const auto q = to(front.port, "POST", "/v1/chat/completions", "{}");
    const auto retried = forward_while_paused(q, ProxyPausePoint::before_connect_failure, [&] {
        recovered = std::make_unique<Served>([&](const HttpRequest& request, HttpResponseWriter& response) {
            a.handle(request, response);
        }, a.served.port);
        // A traverses quarantine and recovery with the same ID. Comparing IDs alone would miss this.
        b.worker_id = a.worker_id.load();
        proxy.refresh();
        require(!proxy.states()[0].healthy, "original worker entered quarantine");
        b.worker_id = "second";
        proxy.refresh();
        require(proxy.states()[0].healthy, "original worker recovered before failure publication");
    });
    require(retried.ok && retried.head.header("x-strix-replica") == "1", "unsent request retries on B");
    require(a.generations == 0 && b.generations == 1, "only the retry reached a worker");
    require(proxy.states()[0].healthy, "stale connect failure marked recovered worker unhealthy");
    const auto status = proxy.status();
    const auto& a_status = status.find("replicas")->as_array()[0];
    require(a_status.find("failed")->as_double() == 0, "stale connect failure counted against recovered worker");
}

enum class AffinityFailure { connect, response, replacement };

void unpinned_affinity_invalidation(AffinityFailure failure) {
    FakeReplica a("A"), b("B");
    if (failure == AffinityFailure::replacement) a.worker_id = "first";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.block_bytes = 64;
    config.work_aware = false;   // this case pins the counting policy's lower-index tie
    ReplicaProxy proxy(config);
    proxy.refresh();
    std::unique_ptr<Served> recovered;
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

    const std::string prefix(128, 'p');
    auto q = to(front.port, "POST", "/v1/chat/completions", prefix);
    q.headers = {{"X-Session-Id", "legacy-session"}};
    std::string body;
    const auto seed = http_fetch(q, body);
    require(seed.ok && seed.head.status == 200 && seed.head.header("x-strix-replica") == "0",
        "seed both unpinned affinities on A");

    if (failure == AffinityFailure::connect) {
        a.served.stop();
        const auto retried = http_fetch(to(front.port, "POST", q.target, "{}"), body);
        require(retried.ok && retried.head.status == 200 && retried.head.header("x-strix-replica") == "1"
            && !proxy.states()[0].healthy && a.generations == 1 && b.generations == 1,
            "current connect failure marks A unhealthy and retries an unrelated request on B");
        recovered = std::make_unique<Served>([&](const HttpRequest& request, HttpResponseWriter& response) {
            a.handle(request, response);
        }, a.served.port);
    } else if (failure == AffinityFailure::response) {
        const auto cut = http_fetch(to(front.port, "POST", "/cut", "{}"), body);
        require(!cut.ok && cut.head.status == 200 && cut.head.header("x-strix-replica") == "0"
            && body == kEventA && !proxy.states()[0].healthy && a.generations == 2 && b.generations == 0,
            "current response failure is truncated and marks A unhealthy without replaying the request");
        a.served.stop();
        recovered = std::make_unique<Served>([&](const HttpRequest& request, HttpResponseWriter& response) {
            a.handle(request, response);
        }, a.served.port);
    } else {
        a.worker_id = "replacement";
    }
    a.busy = 1;
    proxy.refresh();
    const auto states = proxy.states();
    require(states[0].healthy && states[1].healthy && states[0].capacity.slots_busy == 1
        && states[1].capacity.slots_busy == 0, "both replicas healthy and B has lower reported load");

    // A one-slot difference still allows a prefix hit. Probe each affinity independently.
    const auto prefix_route = http_fetch(to(front.port, "POST", q.target, prefix), body);
    q.body = "{}";
    const auto session_route = http_fetch(q, body);
    const auto prefix_replica = prefix_route.head.header("x-strix-replica");
    const auto session_replica = session_route.head.header("x-strix-replica");
    if (!prefix_route.ok || prefix_route.head.status != 200 || !session_route.ok || session_route.head.status != 200
        || prefix_replica != "1" || session_replica != "1")
        throw std::runtime_error(std::string("unpinned affinity survived worker failure or replacement")
            + ": prefix replica=" + prefix_replica + " session replica=" + session_replica);
}

void client_basics(FakeReplica& a) {
    std::string body;
    auto r = http_fetch(to(a.served.port, "GET", "/api/status"), body);
    require(r.ok && r.head.status == 200 && r.request_sent && r.stage == HttpClientStage::done, "client: plain GET");
    require(body.find("\"slots_total\":4") != std::string::npos && r.body_bytes == body.size(), "client: Content-Length body");
    require(r.head.header("content-type") == "application/json", "client: header lookup");

    // Nothing listens on a port that was just released: the failure is reported before any byte is sent.
    std::uint16_t dead = 0;
    { Served gone([](const HttpRequest&, HttpResponseWriter& w) { w.send(200, "text/plain", "x"); }); dead = gone.port; }
    auto q = to(dead, "POST", "/x", "payload");
    q.connect_timeout_ms = 1500;
    r = http_fetch(q, body);
    require(!r.ok && !r.request_sent && r.stage == HttpClientStage::connect && !r.error.empty(), "client: refused connect");

    // A sink abort closes the connection and is reported as cancelled.
    HttpClientSink sink;
    sink.on_data = [](std::string_view) { return false; };
    r = http_exchange(to(a.served.port, "GET", "/v1/models"), sink);
    require(!r.ok && r.cancelled && r.request_sent && r.stage == HttpClientStage::body, "client: sink abort");
}

template<class Action>
void refuses_admission(Action action, std::string_view expected, const char* message) {
    try { action(); }
    catch (const std::invalid_argument& e) {
        if (std::string_view(e.what()).find(expected) != std::string_view::npos) return;
        throw std::runtime_error(std::string(message) + ": " + e.what());
    }
    throw std::runtime_error(std::string(message) + ": admitted");
}

// Two workers with different packs, tiers, numerics or levers can return different tokens for one request: the
// admission requires one execution identity, and a replaced worker with another identity is not routable.
void execution_admission() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.pair = true;
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "did not report execution_identity",
        "a pair launch needs the execution identity");
    config.pair = false;
    ReplicaProxy legacy(config);
    legacy.admit_distinct_workers();
    require(legacy.states()[0].healthy && legacy.states()[1].healthy, "workers without identities keep legacy admission");
    a.execution = "pack1|fast|n1|0";
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "did not report execution_identity",
        "one published identity binds every worker");
    b.execution = "pack1|exact|n1|0";
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "execution_identity differs",
        "different tiers refused");
    b.execution = a.execution.load();
    config.pair = true;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy, "equal identities admitted");
    require(proxy.status().find("execution_identity")->as_string() == "pack1|fast|n1|0", "status names the identity");
    b.worker_id = "replacement";
    b.execution = "pack2|fast|n1|0";
    proxy.refresh();
    require(proxy.states()[0].healthy && !proxy.states()[1].healthy, "a replacement with another pack is not routable");
    b.execution = a.execution.load();
    proxy.refresh();
    require(proxy.states()[1].healthy, "a replacement with the admitted identity is routable");
}

// Dispatch-time admission (cx-pairrev2 HIGH 3): a worker replaced at the admitted socket after the last status sweep
// (other instance, other execution) refuses the placed request before any work; the router quarantines it and the
// request runs on the admitted worker, without waiting for refresh().
void dispatch_admission() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    a.execution = "pack1|exact|n1|0|req1";
    b.execution = "pack1|exact|n1|0|req1";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.pair = true;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    const auto post = [&] {
        HttpClientRequest q;
        q.host = "127.0.0.1"; q.port = front.port; q.method = "POST"; q.target = "/v1/chat/completions";
        q.body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        q.headers.emplace_back("x-strix-expect-worker", "forged");  // a client cannot pin or bypass the check
        std::string body;
        const auto r = http_fetch(q, body);
        return std::make_pair(r, body);
    };
    // Restart between selection and dispatch: B is the least loaded worker, but another process now answers there.
    a.busy = 2;
    proxy.refresh();  // the last sweep before the restart: B admitted and least loaded
    require(proxy.states()[1].healthy && proxy.states()[0].capacity.slots_busy == 2, "sweep sees A busy");
    b.worker_id = "restarted";
    auto [r1, body1] = post();
    require(r1.ok && r1.head.status == 200 && body1.find("\"replica\":\"A\"") != std::string::npos,
        "a replaced worker refuses the placement and the request runs on the admitted worker");
    require(b.refusals == 1 && b.generations == 0, "the replaced worker ran nothing");
    require(!proxy.states()[1].healthy, "the refusing worker is quarantined before the next status sweep");
    require(proxy.status().find("replicas")->as_array()[1].find("refused_at_dispatch")->as_int() == 1,
        "status counts the dispatch refusal");
    // Initial policy mismatch: same instance, but the execution (request contract) changed after admission.
    b.worker_id = "second";
    proxy.refresh();
    require(proxy.states()[1].healthy, "the admitted instance is routable again");
    b.execution = "pack1|exact|n1|0|req2";
    auto [r2, body2] = post();
    require(r2.ok && r2.head.status == 200 && body2.find("\"replica\":\"A\"") != std::string::npos,
        "a worker whose execution changed refuses before work");
    require(b.refusals == 2 && b.generations == 0, "no work on a worker with another request contract");
    // Both refuse: the client gets 503, never a response from a different execution.
    a.execution = "pack9|exact|n1|0|req1";
    a.busy = 0;
    proxy.refresh();
    auto [r3, body3] = post();
    require(r3.ok && r3.head.status == 503 && a.generations == 2, "no admitted worker left: 503, nothing executed");
}

// cx-pairrev3 HIGH 3: an older worker build at the admitted socket (same published instance and execution) ignores the
// expectation headers. Its answer is never relayed: the router quarantines it and places the request on a worker
// that verified the dispatch.
void legacy_worker_not_relayed() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    a.execution = "pack1|exact|n1|0|req1";
    b.execution = "pack1|exact|n1|0|req1";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.pair = true;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    const auto post = [&] {
        HttpClientRequest q;
        q.host = "127.0.0.1"; q.port = front.port; q.method = "POST"; q.target = "/v1/chat/completions";
        q.body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        std::string body;
        const auto r = http_fetch(q, body);
        return std::make_pair(r, body);
    };
    auto [r0, body0] = post();
    require(r0.ok && r0.head.status == 200 && r0.head.header(strix::serve::kAdmittedWorkerHeader).empty() == false,
        "a verifying worker names itself on the head");
    a.busy = 2;
    proxy.refresh();
    b.legacy = true;
    const int before = b.generations.load();
    auto [r1, body1] = post();
    require(r1.ok && r1.head.status == 200 && body1.find("\"replica\":\"A\"") != std::string::npos,
        "an unverified answer is not relayed; the request runs on the verifying worker");
    require(b.generations.load() == before + 1 && b.refusals == 0, "the legacy worker ignored the expectations");
    require(!proxy.states()[1].healthy, "the unverified worker is quarantined");
    require(proxy.status().find("replicas")->as_array()[1].find("unverified_at_dispatch")->as_int() == 1,
        "status counts the unverified dispatch");
}

// An admitted worker that rejects the client's key answers 401 before its dispatch check (no admission header): the
// proxy relays that status and keeps the worker healthy (no quarantine, no retry to exhaustion).
void auth_error_relayed() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    a.execution = b.execution = "pack1|exact|n1|0|req1";
    a.api_key = b.api_key = "k1";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.pair = true;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    HttpClientRequest q;
    q.host = "127.0.0.1"; q.port = front.port; q.method = "POST"; q.target = "/v1/chat/completions";
    q.body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    q.headers = {{"Authorization", "Bearer wrong"}};
    std::string body;
    const auto r = http_fetch(q, body);
    require(r.ok && r.head.status == 401, "an authentication failure keeps its status through the proxy");
    require(proxy.states()[0].healthy && proxy.states()[1].healthy, "an auth failure does not quarantine an admitted worker");
    const auto rows = proxy.status().find("replicas")->as_array();
    require(rows[0].find("unverified_at_dispatch")->as_int() == 0 && rows[1].find("unverified_at_dispatch")->as_int() == 0,
        "an auth failure is not an unverified dispatch");
    q.headers = {{"Authorization", "Bearer k1"}};
    const auto ok = http_fetch(q, body);
    require(ok.ok && ok.head.status == 200 && !ok.head.header(strix::serve::kAdmittedWorkerHeader).empty(),
        "the right key is served by a verifying worker");
}

// ---- Work-aware front end: live estimators, slot-cap admission queue, worker-published KV ----

Json router_status(std::uint16_t front_port) {
    std::string body;
    const auto r = http_fetch(to(front_port, "GET", "/router/status"), body);
    require(r.ok && r.head.status == 200, "router status");
    return parse_json(body);
}

double number(const Json& object, const char* key) {
    const Json* value = object.find(key);
    require(value && value->is_number(), key);
    return value->as_double();
}

template<class Condition>
bool eventually(Condition&& condition, std::chrono::milliseconds limit = 10s) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        if (condition()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return condition();
}

// The estimators that placement reads were never written: every completed stream now feeds them.
void live_estimators() {
    FakeReplica a("A"), b("B");
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    ReplicaProxy proxy(config);
    proxy.refresh();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    auto status = router_status(front.port);
    require(status.find("work_aware")->as_bool() && status.find("slot_cap")->as_bool() &&
            status.find("idle_peer_guard")->as_bool(), "work-aware placement, slot cap and guard are the defaults");
    for (const auto& row : status.find("replicas")->as_array())
        require(number(row, "ewma_ms_per_token") == 0.0 && number(row, "ewma_prefill_ms_per_ktok") == 0.0,
            "unmeasured before the first completion");

    const std::string prompt = "{\"prompt\":\"" + std::string(4000, 'w') + "\",\"max_tokens\":64,\"stream\":true}";
    std::string body;
    const auto first = http_fetch(to(front.port, "POST", "/v1/completions", prompt), body);
    require(first.ok && first.head.status == 200 && body.ends_with(kDone), "paced stream passes through");
    const auto replica = static_cast<std::size_t>(std::stoul(first.head.header("x-strix-replica")));
    status = router_status(front.port);
    const auto& row = status.find("replicas")->as_array()[replica];
    // Six events four milliseconds apart plus the terminator: at least 3 ms per event whatever the scheduler does.
    require(number(row, "ewma_ms_per_token") >= 2.0 && number(row, "ewma_ms_per_token") < 2000.0,
        "per-token estimator updated on completion");
    require(number(row, "ewma_prefill_ms_per_ktok") > 0.0, "time-to-first-token estimator updated at the first event");
    require(number(row, "prefill_tokens_inflight") == 0.0 && number(row, "decode_slots_inflight") == 0.0 &&
            number(row, "inflight") == 0.0, "both ledgers are empty after completion");
    const auto& idle = status.find("replicas")->as_array()[1U - replica];
    require(number(idle, "ewma_ms_per_token") == 0.0, "the replica that served nothing stays unmeasured");
    proxy.refresh();
    require(proxy.states()[replica].ewma_ms_per_token >= 2.0 && proxy.states()[replica].ewma_prefill_ms_per_ktok > 0.0,
        "a status sweep carries the live estimators into the replica state");

    // While a stream is open its prompt has left prefill and it holds one decode slot.
    a.hold = b.hold = true;
    auto open = std::async(std::launch::async, [&] {
        std::string ignored;
        return http_fetch(to(front.port, "POST", "/v1/completions", prompt), ignored);
    });
    require(eventually([&] {
        std::uint64_t slots = 0, prefilling = 0;
        const auto open_status = router_status(front.port);
        for (const auto& r : open_status.find("replicas")->as_array()) {
            slots += static_cast<std::uint64_t>(number(r, "decode_slots_inflight"));
            prefilling += static_cast<std::uint64_t>(number(r, "prefill_tokens_inflight"));
        }
        return slots == 1 && prefilling == 0 && a.active + b.active == 1;
    }), "an open stream: one decode slot, no prefill tokens");
    a.hold = b.hold = false;
    require(open.get().ok, "held stream completes");

    // A non-generation route and a failed stream give no sample.
    const auto before = number(router_status(front.port).find("replicas")->as_array()[replica], "ewma_ms_per_token");
    (void)http_fetch(to(front.port, "GET", "/v1/models"), body);
    require(number(router_status(front.port).find("replicas")->as_array()[replica], "ewma_ms_per_token") == before,
        "only generation streams are measured");
}

// Two one-slot workers: the third concurrent request waits for a completion instead of overbooking a worker.
void slot_cap_queue() {
    FakeReplica a("A"), b("B");
    a.slots_total = b.slots_total = 1;
    a.hold = b.hold = true;
    const std::string prompt = "{\"prompt\":\"" + std::string(256, 's') + "\",\"max_tokens\":16,\"stream\":true}";
    const auto stream = [&](std::uint16_t port) {
        return std::async(std::launch::async, [&, port] {
            std::string body;
            auto result = http_fetch(to(port, "POST", "/v1/completions", prompt), body);
            return std::pair(result, body);
        });
    };
    {
        ReplicaProxyConfig config;
        config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
        config.block_bytes = 64;
        ReplicaProxy proxy(config);
        proxy.refresh();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
        auto one = stream(front.port), two = stream(front.port);
        require(eventually([&] { return a.active == 1 && b.active == 1; }),
            "a shared-prefix pair of requests lands 1-vs-1, never 2-vs-0");
        auto three = stream(front.port);
        require(eventually([&] { return number(router_status(front.port), "queued") == 1.0; }),
            "the third request waits in the admission queue");
        require(a.peak == 1 && b.peak == 1 && a.generations + b.generations == 2,
            "no worker ever holds more requests than its slots");
        // The status poll must not admit it either: both workers still report every slot taken by this router.
        proxy.refresh();
        std::this_thread::sleep_for(50ms);
        require(a.generations + b.generations == 2 && number(router_status(front.port), "queued") == 1.0,
            "a sweep without a completion admits nothing");
        a.hold = false;
        const auto third = three.get();
        require(third.first.ok && third.first.head.status == 200 && third.second.ends_with(kDone) &&
                third.first.head.header("x-strix-replica") == "0", "the waiter takes the slot that freed");
        b.hold = false;
        require(one.get().first.ok && two.get().first.ok, "held streams complete");
        const auto status = router_status(front.port);
        require(a.peak == 1 && b.peak == 1 && number(status, "queued") == 0.0 && number(status, "queued_total") == 1.0 &&
                number(status, "queue_timeouts") == 0.0 && number(status, "unplaced") == 0.0, "queue counters");
    }
    // Bounded: a wait that runs out is a clean 503 with Retry-After, and the worker was never overbooked.
    a.hold = b.hold = true;
    a.peak = b.peak = 0;
    {
        ReplicaProxyConfig config;
        config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
        config.queue_timeout_ms = 150;
        ReplicaProxy proxy(config);
        proxy.refresh();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
        auto one = stream(front.port), two = stream(front.port);
        require(eventually([&] { return a.active == 1 && b.active == 1; }), "both slots taken");
        const auto began = std::chrono::steady_clock::now();
        const auto late = stream(front.port).get();
        require(late.first.ok && late.first.head.status == 503 && late.first.head.header("retry-after") == "1" &&
                late.second.find("admission timeout") != std::string::npos &&
                std::chrono::steady_clock::now() - began >= 150ms, "queue timeout: 503 with Retry-After");
        require(a.peak == 1 && b.peak == 1, "the timed-out request reached no worker");
        const auto status = router_status(front.port);
        require(number(status, "queue_timeouts") == 1.0 && number(status, "unplaced") == 1.0, "timeout counters");
        a.hold = b.hold = false;
        require(one.get().first.ok && two.get().first.ok, "held streams complete");
    }
    // max_queued = 0: no queue, the saturated request is refused at once. slot_cap = false: the previous behaviour.
    a.hold = b.hold = true;
    a.peak = b.peak = 0;
    {
        ReplicaProxyConfig config;
        config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
        config.max_queued = 0;
        ReplicaProxy proxy(config);
        proxy.refresh();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
        auto one = stream(front.port), two = stream(front.port);
        require(eventually([&] { return a.active == 1 && b.active == 1; }), "both slots taken");
        const auto refused = stream(front.port).get();
        require(refused.first.head.status == 503 && refused.second.find("queue is full") != std::string::npos &&
                number(router_status(front.port), "queue_rejected") == 1.0, "queue disabled: 503 at once");

        ReplicaProxyConfig open_config = config;
        open_config.slot_cap = false;
        ReplicaProxy open_proxy(open_config);
        open_proxy.refresh();
        Served open_front([&](const HttpRequest& q, HttpResponseWriter& r) { open_proxy.handle(q, r); });
        auto extra = stream(open_front.port);
        require(eventually([&] { return a.active + b.active == 3; }), "slot cap off forwards past slots_total");
        a.hold = b.hold = false;
        require(one.get().first.ok && two.get().first.ok && extra.get().first.ok, "held streams complete");
    }
}

// The KV credit per token comes from the workers' status; --kv-bytes-per-token stays as the explicit override.
void worker_published_kv() {
    FakeReplica a("A"), b("B");
    a.kv_per_token = b.kv_per_token = 100;
    a.kv_free = 10'000;       // room for 100 tokens
    b.kv_free = 10'000'000;
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    ReplicaProxy proxy(config);
    proxy.refresh();
    require(proxy.states()[0].kv_bytes_per_token == 100, "status carries the published layout");
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    auto status = router_status(front.port);
    require(number(status, "kv_bytes_per_token") == 100.0 &&
            status.find("kv_bytes_per_token_source")->as_string() == "worker", "router adopts the workers' value");
    const std::string prompt = "{\"prompt\":\"" + std::string(2000, 'k') + "\",\"max_tokens\":64,\"stream\":true}";
    std::string body;
    for (int i = 0; i < 3; ++i) {
        const auto r = http_fetch(to(front.port, "POST", "/v1/completions", prompt), body);
        require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "1",
            "a request that needs more KV than a worker has free never lands on it");
    }
    b.kv_free = 0;
    proxy.refresh();
    const auto none = http_fetch(to(front.port, "POST", "/v1/completions", prompt), body);
    require(none.head.status == 503 && body.find("KV capacity") != std::string::npos, "no worker has the KV: 503");

    config.kv_bytes_per_token = 1;
    ReplicaProxy pinned(config);
    pinned.refresh();
    status = pinned.status();
    require(number(status, "kv_bytes_per_token") == 1.0 &&
            status.find("kv_bytes_per_token_source")->as_string() == "config", "the explicit value wins");
}

void run() {
    FakeReplica a("A"), b("B");
    client_basics(a);

    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.block_bytes = 64;
    config.connect_timeout_ms = 1500;
    ReplicaProxy proxy(config);
    require(proxy.states()[0].healthy == false, "replicas are unhealthy until the first status read");
    proxy.refresh();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy, "both replicas healthy");
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    std::string body;

    // Router-owned routes.
    auto r = http_fetch(to(front.port, "GET", "/health"), body);
    require(r.ok && r.head.status == 200 && body.find("\"replicas_healthy\":2") != std::string::npos, "router health");

    // Non-stream request: same status, type, body and headers as the replica sends; credentials pass through.
    const std::string plain = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    auto q = to(front.port, "POST", "/v1/chat/completions", plain);
    q.headers = {{"Content-Type", "application/json"}, {"Authorization", "Bearer k"}};
    r = http_fetch(q, body);
    require(r.ok && r.head.status == 200 && body == "{\"replica\":\"A\",\"echo\":" + std::to_string(plain.size()) + "}", "plain body passes through");
    require(r.head.header("content-type") == "application/json" && r.head.header("x-request-id") == "req-A"
        && r.head.header("x-strix-replica") == "0" && r.head.header("content-length") == std::to_string(body.size()),
        "plain headers pass through");
    require(a.last_auth == "Bearer k" && a.generations == 1 && b.generations == 0, "request reached exactly one replica");

    // SSE: events arrive one by one, bytes unchanged.
    const std::string stream = "{\"model\":\"m\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    std::string events;
    std::vector<std::size_t> pieces;
    HttpClientSink sink;
    std::string seen_type;
    sink.on_head = [&](const HttpClientHead& head) { seen_type = head.header("content-type"); return true; };
    sink.on_data = [&](std::string_view data) {
        events.append(data);
        pieces.push_back(data.size());
        if (events == kEventA) { a.release_second = true; b.release_second = true; }
        return true;
    };
    r = http_exchange(to(front.port, "POST", "/v1/chat/completions", stream), sink);
    require(r.ok && r.head.status == 200 && seen_type == "text/event-stream", "SSE head");
    require(events == kEventA + kEventB + kDone, "SSE bytes unchanged");
    require(pieces.size() >= 2 && pieces.front() == kEventA.size(), "first SSE event was delivered before the second was produced");
    require(a.generations + b.generations == 2, "one generation per request");

    // Cancel: the client leaves mid-stream, the replica sees its own client go away.
    int taken = 0;
    HttpClientSink leaving;
    leaving.on_data = [&](std::string_view) { return ++taken < 3; };
    r = http_exchange(to(front.port, "POST", "/endless", "{}"), leaving);
    require(r.cancelled && !r.ok, "client aborted the stream");
    require(wait_until(a.saw_client_gone) || wait_until(b.saw_client_gone, 1ms), "cancel reached the replica");

    // No duplicate after a failure once the request was sent: a cut stream and a 500 are both final.
    int before_a = a.generations, before_b = b.generations;
    events.clear();
    HttpClientSink collect;
    collect.on_data = [&](std::string_view data) { events.append(data); return true; };
    r = http_exchange(to(front.port, "POST", "/cut", "{}"), collect);
    require(!r.ok && r.head.status == 200 && events == kEventA, "cut stream delivers what the replica sent and nothing else");
    require((a.generations - before_a) + (b.generations - before_b) == 1, "cut stream is not replayed on the other replica");
    before_a = a.generations; before_b = b.generations;
    r = http_fetch(to(front.port, "POST", "/fail", "{}"), body);
    require(r.ok && r.head.status == 500 && (body == "{\"error\":\"A\"}" || body == "{\"error\":\"B\"}"), "replica error passes through");
    require((a.generations - before_a) + (b.generations - before_b) == 1, "a failed request is not retried");

    // Session stickiness through the front end: the same session returns to its replica whatever the load.
    b.busy = 0; a.busy = 2;
    proxy.refresh();
    q = to(front.port, "POST", "/v1/chat/completions", plain);
    q.headers = {{"X-Session-Id", "conv-7"}};
    r = http_fetch(q, body);
    require(r.ok && r.head.header("x-strix-replica") == "1", "new session placed on the less busy replica");
    a.busy = 0; b.busy = 3;
    proxy.refresh();
    r = http_fetch(q, body);
    require(r.ok && r.head.header("x-strix-replica") == "1", "session stays on its replica");
    r = http_fetch(to(front.port, "GET", "/v1/models"), body);
    require(r.ok && body == "{\"data\":[\"A\"]}", "unkeyed request goes to the less busy replica");

    // Draining replica takes nothing new.
    b.busy = 0; a.busy = 0; a.draining = true;
    proxy.refresh();
    require(!proxy.states()[0].healthy && proxy.states()[1].healthy, "draining replica is skipped");
    r = http_fetch(to(front.port, "GET", "/v1/models"), body);
    require(r.ok && body == "{\"data\":[\"B\"]}", "request avoids the draining replica");
    a.draining = false;
    proxy.refresh();

    // Replica gone between two status reads: nothing was sent to it, so the request moves to the other one.
    b.busy = 3;
    proxy.refresh();
    before_b = b.generations;
    a.served.stop();
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", plain), body);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "1", "refused connection moves to the other replica");
    require(b.generations - before_b == 1, "moved request ran once");
    require(!proxy.states()[0].healthy, "refusing replica is marked unhealthy at once");
    r = http_fetch(to(front.port, "GET", "/router/status"), body);
    require(r.ok && body.find("\"retried_before_send\":1") != std::string::npos, "router status counts the move");

    // No replica left: 503, nothing invented.
    b.served.stop();
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", plain), body);
    require(r.ok && r.head.status == 503 && body.find("no healthy replica") != std::string::npos, "no replica: 503");
    proxy.refresh();
    r = http_fetch(to(front.port, "GET", "/health"), body);
    require(r.ok && r.head.status == 503, "router health reports no replica");

    require(parse_replica_endpoint("http://node-b:8080/") && parse_replica_endpoint("http://node-b:8080/")->port == 8080
        && parse_replica_endpoint("10.0.0.2:9000")->host == "10.0.0.2", "endpoint parsing");
    require(!parse_replica_endpoint("node-b") && !parse_replica_endpoint("node-b:0") && !parse_replica_endpoint("node-b:99999")
        && !parse_replica_endpoint(":80") && !parse_replica_endpoint("http://a/b:80"), "malformed endpoints rejected");
    require_distinct_replicas({{"127.0.0.1", 18196}, {"127.0.0.1", 18197}, {"127.0.0.2", 18196}});
    for (const auto& [first, second] : {
            std::pair{"127.0.0.1:18196", "http://127.0.0.1:18196/"},
            std::pair{"http://[::1]:18196", "http://[0:0:0:0:0:0:0:1]:18196"},
            std::pair{"[::1]:18196", "http://[0000:0::0001]:18196/"},
            std::pair{"[2001:DB8::A]:18196", "[2001:db8:0:0:0:0:0:a]:18196"},
            std::pair{"127.0.0.1:18196", "http://[::ffff:127.0.0.1]:18196"},
            std::pair{"http://[::ffff:7f00:1]:18196", "127.0.0.1:18196"}})
        rejects_alias(first, second);
#ifndef _WIN32
    rejects_alias("127.0.0.1:18196", "127.1:18196");
    rejects_alias("10.0.0.2:18196", "0x0a.0.0.02:18196");
#endif
}

} // namespace

int main(int argc, char** argv) {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    try {
        const auto selected = argc == 2 ? std::string_view(argv[1]) : std::string_view{};
        if (argc > 2 || (argc == 2 && selected != "scoped-alias" && selected != "scoped-uri" &&
            selected != "named-alias" && selected != "numeric-scopes" && selected != "quarantine-placement" &&
            selected != "late-connect-failure" && selected != "unpinned-recovery" && selected != "unpinned-replacement" &&
            selected != "unpinned-response" && selected != "execution-admission" && selected != "dispatch-admission" &&
            selected != "legacy-worker" && selected != "auth-error" && selected != "live-estimators" &&
            selected != "slot-cap-queue" && selected != "published-kv"))
            throw std::invalid_argument("unknown replica proxy test selector");
        if (selected.empty() || selected == "scoped-alias") scoped_alias();
        if (selected.empty() || selected == "scoped-uri") scoped_uri();
        if (selected.empty() || selected == "named-alias") rejects_alias("localhost:18196", "127.0.0.1:18196");
        if (selected.empty() || selected == "numeric-scopes") distinct_numeric_scopes();
        if (selected.empty() || selected == "quarantine-placement") quarantine_during_placement();
        if (selected.empty() || selected == "late-connect-failure") late_connect_failure();
        if (selected.empty() || selected == "unpinned-recovery") unpinned_affinity_invalidation(AffinityFailure::connect);
        if (selected.empty() || selected == "unpinned-replacement") unpinned_affinity_invalidation(AffinityFailure::replacement);
        if (selected.empty() || selected == "unpinned-response") unpinned_affinity_invalidation(AffinityFailure::response);
        if (selected.empty() || selected == "execution-admission") execution_admission();
        if (selected.empty() || selected == "dispatch-admission") dispatch_admission();
        if (selected.empty() || selected == "legacy-worker") legacy_worker_not_relayed();
        if (selected.empty() || selected == "auth-error") auth_error_relayed();
        if (selected.empty() || selected == "live-estimators") live_estimators();
        if (selected.empty() || selected == "slot-cap-queue") slot_cap_queue();
        if (selected.empty() || selected == "published-kv") worker_published_kv();
        if (selected.empty()) run();
    } catch (const std::exception& e) {
        std::cerr << "replica_proxy_tests: " << e.what() << "\n";
        return 1;
    }
    std::cout << "replica_proxy_tests: ok\n";
    return 0;
}

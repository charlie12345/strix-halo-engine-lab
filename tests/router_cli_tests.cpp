// strix-router command line (strix/serve/router_cli.hpp, strix/serve/router_options.hpp): the policy preset, the
// precedence of explicit switches over it, the incumbent defaults, and the one option table the launchers forward.

#include "strix/serve/router_cli.hpp"
#include "strix/serve/router_options.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace strix::serve;

int failures = 0;
void require(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

RouterCommandLine parse(std::vector<std::string_view> args) {
    std::vector<std::string_view> all{"--replica", "http://127.0.0.1:18080", "--replica", "http://127.0.0.1:18081"};
    all.insert(all.end(), args.begin(), args.end());
    return parse_router_command_line(all);
}

template <class F>
void refuses(F&& fn, std::string_view needle, const std::string& what) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        require(std::string_view(e.what()).find(needle) != std::string_view::npos, what + ": " + e.what());
        return;
    }
    require(false, what + ": accepted");
}

void incumbent_default() {
    const auto c = parse({});
    require(c.preset == router_options::Preset::incumbent && c.proxy.policy_preset == "incumbent", "default preset");
    require(c.proxy.work == WorkPolicy::count && !c.proxy.idle_peer_guard && !c.proxy.slot_cap &&
            !c.proxy.kv_from_workers && !c.proxy.kv_require_every_worker && c.proxy.kv_bytes_per_token == 0U,
            "no switch: the incumbent placement, byte for byte the earlier defaults");
    require(c.server.port == 8090 && c.server.max_connections == 256U && c.poll_ms == 250, "listener defaults");
    const auto explicit_incumbent = parse({"--preset", "incumbent"});
    require(explicit_incumbent.proxy.work == WorkPolicy::count && !explicit_incumbent.proxy.slot_cap,
            "--preset incumbent states the default");
    const auto json = router_policy_json(c);
    require(json.find("work_policy")->as_string() == "count" && json.find("kv_reservation")->as_string() == "off" &&
            json.find("policy_preset")->as_string() == "incumbent", "effective policy reports the default");
}

void optimal_preset() {
    for (const auto& spelling : {std::vector<std::string_view>{"--preset", "optimal"},
                                 std::vector<std::string_view>{"--preset=optimal"}}) {
        const auto c = parse(spelling);
        require(c.preset == router_options::Preset::optimal && c.proxy.policy_preset == "optimal", "optimal preset");
        require(c.proxy.work == WorkPolicy::priced && c.proxy.idle_peer_guard && c.proxy.slot_cap,
                "optimal = --work-aware=priced --idle-peer-guard --slot-cap");
        require(c.proxy.kv_from_workers && c.proxy.kv_require_every_worker && c.proxy.kv_bytes_per_token == 0U,
                "optimal adopts the published KV credit only while every healthy worker publishes it");
        const auto json = router_policy_json(c);
        require(json.find("kv_reservation")->as_string() == "worker-if-every-worker-publishes" &&
                json.find("work_policy")->as_string() == "priced" && json.find("slot_cap")->as_bool() &&
                json.find("idle_peer_guard")->as_bool(), "effective policy reports the preset");
    }
    // An explicit switch wins over the preset whatever its position.
    for (const auto& order : {std::vector<std::string_view>{"--preset", "optimal", "--no-slot-cap"},
                              std::vector<std::string_view>{"--no-slot-cap", "--preset", "optimal"}}) {
        const auto c = parse(order);
        require(!c.proxy.slot_cap && c.proxy.idle_peer_guard && c.proxy.work == WorkPolicy::priced,
                "--no-slot-cap keeps the rest of the preset");
    }
    auto c = parse({"--work-aware=tokens", "--preset", "optimal", "--no-idle-peer-guard"});
    require(c.proxy.work == WorkPolicy::tokens && !c.proxy.idle_peer_guard && c.proxy.slot_cap,
            "explicit work policy and guard win over the preset");
    c = parse({"--preset", "optimal", "--kv-bytes-per-token", "0"});
    require(!c.proxy.kv_from_workers && c.proxy.kv_bytes_per_token == 0U, "--kv-bytes-per-token 0 turns the credit off");
    c = parse({"--kv-bytes-per-token", "worker", "--preset", "optimal"});
    require(c.proxy.kv_from_workers && !c.proxy.kv_require_every_worker, "explicit worker keeps its own meaning");
    c = parse({"--preset", "optimal", "--kv-bytes-per-token", "4096"});
    require(c.proxy.kv_bytes_per_token == 4096U && router_policy_json(c).find("kv_reservation")->as_string() == "config",
            "an explicit byte count wins");
    refuses([] { (void)parse({"--preset", "fastest"}); }, "--preset: expected optimal or incumbent", "unknown preset");
    refuses([] { (void)parse({"--preset", "optimal", "--preset", "optimal"}); }, "duplicate --preset", "duplicate preset");
}

void values_and_errors() {
    const auto c = parse({"--listen", "0.0.0.0:9000", "--poll-ms=40", "--max-queued", "8", "--queue-timeout-ms=500",
                          "--cohort-dilation", "0.03", "--guard-cost-ratio", "0.9", "--block-bytes", "64",
                          "--description", "m.toml", "--placement", "replica", "--profile", "fast", "--pair",
                          "--print-effective-config"});
    require(c.server.bind_address == "0.0.0.0" && c.server.port == 9000 && c.poll_ms == 40 && c.proxy.max_queued == 8U &&
            c.proxy.queue_timeout_ms == 500 && c.proxy.cohort_dilation == 0.03 && c.proxy.guard_cost_ratio == 0.9 &&
            c.proxy.block_bytes == 64U && c.description_path == "m.toml" && c.explicit_replica && c.tier == "fast" &&
            c.proxy.pair && c.print, "every value reaches its field, --name=value included");
    refuses([] { (void)parse({"--work-aware=fast"}); }, "--work-aware: expected tokens or priced", "bad work policy");
    refuses([] { (void)parse({"--cohort-dilation", "-1"}); }, "--cohort-dilation: expected a number", "bad dilation");
    refuses([] { (void)parse({"--poll-ms"}); }, "--poll-ms: missing value", "missing value");
    refuses([] { (void)parse({"--frobnicate"}); }, "unknown option --frobnicate", "unknown option");
    refuses([] { (void)parse({"--placement", "layers"}); }, "--placement requires replica", "placement form");
    refuses([] { (void)parse({"--pair", "--pair"}); }, "duplicate --pair", "duplicate pair");
    require(parse_router_command_line(std::vector<std::string_view>{"--help"}).help, "--help");
}

// Every forwarded option of the table is accepted by the router's parser (one table, no drift), and the launcher
// helper keeps the arguments unchanged while refusing what it owns.
void one_table() {
    for (const auto& option : router_options::kOptions) {
        if (!option.forwarded) continue;
        std::vector<std::string_view> args{option.name};
        const std::string_view sample = option.name == "--preset" ? "optimal"
            : option.name == "--placement" ? "replica"
            : option.name == "--kv-bytes-per-token" ? "worker"
            : option.name == "--status-target" ? "/api/status"
            : option.name == "--guard-cost-ratio" ? "0.85"
            : option.name == "--poll-ms" ? "250" : "16";
        if (option.takes_value) args.push_back(sample);
        try {
            (void)parse(args);
        } catch (const std::exception& e) {
            require(false, std::string("router parser accepts the table option ") + std::string(option.name) + ": " + e.what());
        }
    }
    const std::vector<std::string> forwarded{"--preset", "optimal", "--no-slot-cap", "--max-queued=8", "--poll-ms", "40"};
    require(router_options::launcher_arguments(forwarded) == forwarded, "launcher forwards router options unchanged");
    refuses([] { (void)router_options::launcher_arguments(std::vector<std::string>{"--listen", "0.0.0.0:1"}); },
            "--listen is set by the launcher itself", "launcher owns --listen");
    refuses([] { (void)router_options::launcher_arguments(std::vector<std::string>{"--context", "8192"}); },
            "is not a strix-router option", "engine option refused on a pair launch");
    refuses([] { (void)router_options::launcher_arguments(std::vector<std::string>{"--max-queued"}); },
            "--max-queued: missing value", "missing forwarded value");
}

} // namespace

int main() {
    try {
        incumbent_default();
        optimal_preset();
        values_and_errors();
        one_table();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "router cli: incumbent default, optimal preset and explicit-switch precedence, one option table\n";
    return 0;
}

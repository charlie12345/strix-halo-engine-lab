#include "strix/pair/mode.hpp"

#include <iostream>

namespace {
namespace pair = strix::pair;
namespace deploy = strix::deploy;
constexpr std::uint64_t GiB = 1ULL << 30;

void check(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

deploy::DeviceFacts profile(std::uint64_t gib) {
    deploy::DeviceFacts d;
    d.mem_total_bytes = gib * GiB;
    d.mem_free_bytes = (gib - 4U) * GiB;
    d.source = "test-profile";
    d.unified = true;
    return d;
}

pair::ModeInventory fixture(std::uint64_t weights, std::uint64_t shard) {
    const auto footprint = [](std::uint64_t bytes) {
        deploy::Footprint f;
        f.weights = bytes;
        f.kv_per_token = 64U * 1024U;
        f.workspace = 5 * GiB;
        f.staging = GiB;
        f.elastic_extra.emplace_back("optional-cache", 2 * GiB);
        return f;
    };
    return {[=](unsigned) { return footprint(weights); }, [=](unsigned) { return footprint(shard); },
            true, "ep/tp", true};
}
} // namespace

int main() try {
    using Mode = pair::StartupMode;
    const std::array small{profile(128), profile(128)};
    const std::array large{profile(192), profile(192)};
    const std::array mixed{profile(128), profile(192)};
    const auto qwen = fixture(24 * GiB, 13 * GiB);
    auto deepseek = fixture(158 * GiB, 81 * GiB);
    const auto resolve = [](const auto& nodes, const auto& model, Mode mode = Mode::automatic) {
        return pair::resolve_mode(mode, nodes, 32768, 4, 8 * GiB, model);
    };
    check(resolve(small, qwen).effective == Mode::replica, "Qwen4 at 128 GiB");
    check(resolve(large, qwen).effective == Mode::replica, "Qwen4 at 192 GiB");
    check(resolve(small, deepseek).effective == Mode::split, "DeepSeek V4.1 at 128 GiB");
    check(resolve(large, deepseek).effective == Mode::replica, "DeepSeek V4.1 at 192 GiB");
    const auto hetero = resolve(mixed, deepseek);
    check(hetero.effective == Mode::replica && !hetero.replicas[0] && hetero.replicas[1], "mixed ranks");
    check(hetero.whole[1]->kv_bytes == 8 * GiB, "context times all slots");
    check(hetero.whole[1]->free_after_bytes == 6 * GiB, "margin and optional cache charged once");
    check(resolve(mixed, deepseek, Mode::disaggregate).effective == std::nullopt, "handoff needs both footprints");
    check(resolve(large, deepseek, Mode::disaggregate).effective == Mode::disaggregate, "explicit handoff");
    check(resolve(small, deepseek, Mode::replica).effective == std::nullopt, "explicit replica fails without fallback");
    check(resolve(large, deepseek, Mode::split).effective == Mode::split, "explicit split");
    check(resolve(std::span(small).first(1), deepseek).preferred == std::nullopt, "unknown peer stays pending");
    const auto rank1 = pair::mode_inspection_devices(deploy::Spec{}, 1, large[1]);
    const auto pending = resolve(rank1, deepseek);
    check(!pending.preferred && pending.memory[0].total == 0 && pending.memory[1].total == large[1].mem_total_bytes,
          "inspection retains the observed rank number while the peer is unknown");
    auto tighter = large;
    tighter[0].mem_free_bytes = 128 * GiB;
    check(!resolve(tighter, deepseek).replicas[0] && resolve(tighter, deepseek).replicas[1],
          "placement uses available bytes instead of installed memory");
    auto asymmetric = deepseek;
    asymmetric.whole = [](unsigned rank) {
        deploy::Footprint f;
        f.weights = 158 * GiB;
        f.workspace = rank == 0 ? 32 * GiB : 2 * GiB;
        return f;
    };
    check(!resolve(large, asymmetric).replicas[0] && resolve(large, asymmetric).replicas[1],
          "each worker's native owner census participates in placement");
    deepseek.replica_bound = false;
    const auto conservative = resolve(large, deepseek);
    check(conservative.preferred == Mode::replica && conservative.effective == Mode::split, "unbound replica keeps split executor");
    std::optional<Mode> cli, http;
    pair::take_mode(cli, "--pair-mode=split", [] { return "unused"; });
    pair::take_mode(http, "--pair-mode", [] { return "split"; });
    check(pair::mode_json(resolve(large, deepseek, *cli)).dump() ==
          pair::mode_json(resolve(large, deepseek, *http)).dump(), "same mode and receipt through both flag spellings");
    try { pair::take_mode(cli, "--pair-mode=replica", [] { return "unused"; }); }
    catch (const std::invalid_argument&) { return 0; }
    throw std::runtime_error("duplicate mode accepted");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

// Order and size rules of the shared drafter discovery (include/strix/session/drafter_discovery.hpp).
#include "strix/qwen35/mtp/mtp_draft_discovery.hpp"
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace strix::session;
namespace {
void require(bool value, const char* why) { if (!value) throw std::runtime_error(why); }
void make(const std::filesystem::path& path, std::uint64_t bytes) {
    std::filesystem::create_directories(path.parent_path());
    { std::ofstream file(path, std::ios::binary); file << 'x'; }
    std::filesystem::resize_file(path, bytes);
}
} // namespace

int main() try {
    const auto dir = std::filesystem::temp_directory_path() /
        ("strix-drafter-discovery-" + std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    struct Cleanup { std::filesystem::path p; ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); } } cleanup{dir};
    const std::array<DrafterCandidate, 3> registry{{
        {"base", "MTP/base.gguf", "base.gguf", 1000},
        {"best", "export/best.gguf", "best.gguf", 2000},
        {"other", "MTP/other.gguf", "other.gguf", 3000}}};
    const auto model = dir / "model.gguf";

    std::vector<std::string> rejected;
    require(!discover_drafter_sidecar(model, registry, "best", &rejected).has_value() && rejected.empty(), "nothing beside the model");

    make(dir / "MTP/base.gguf", 999);
    require(!discover_drafter_sidecar(model, registry, "best", &rejected).has_value() && rejected.size() == 1U &&
        rejected[0].find("is 999 bytes") != std::string::npos && rejected[0].find("'base' expects 1000") != std::string::npos,
        "wrong size is refused and named");

    make(dir / "MTP/base.gguf", 1000);
    auto found = discover_drafter_sidecar(model, registry, "best");
    require(found && found->name == "base" && found->path == dir / "MTP/base.gguf" && found->bytes == 1000U &&
        found->index == 0U && found->how == "registry drafter 'base' at MTP/base.gguf", "source path found");

    make(dir / "best.gguf", 2000);  // logical name beside the model, preferred over the earlier registry entry
    found = discover_drafter_sidecar(model, registry, "best");
    require(found && found->name == "best" && found->path == dir / "best.gguf" &&
        found->how == "registry drafter 'best' by logical name beside the model", "preferred candidate wins, logical name");
    found = discover_drafter_sidecar(model, registry, "");
    require(found && found->name == "base", "without a preferred name the registry order decides");

    make(dir / "export/best.gguf", 2000);  // the source path is tried before the logical name
    found = discover_drafter_sidecar(model, registry, "best");
    require(found && found->path == dir / "export/best.gguf", "source path before logical name");

    // The engine's drafter directory: the logical name inside MTP/ is found, after the source path and before the
    // logical name beside the model; the recommended candidate still comes first.
    {
        const auto mtp_dir = dir / "mtpdir";
        std::filesystem::create_directories(mtp_dir);
        const auto mtp_model = mtp_dir / "model.gguf";
        const std::array<DrafterCandidate, 2> shipped{{{"base", "MTP/base.gguf", "base.gguf", 1000, "MTP"},
                                                      {"best", "export/best.gguf", "best.gguf", 2000, "MTP"}}};
        make(mtp_dir / "MTP/base.gguf", 1000);
        make(mtp_dir / "MTP/best.gguf", 2000);
        auto in_mtp = discover_drafter_sidecar(mtp_model, shipped, "best");
        require(in_mtp && in_mtp->name == "best" && in_mtp->path == mtp_dir / "MTP/best.gguf" &&
            in_mtp->how == "registry drafter 'best' by logical name in MTP/", "recommended drafter found in MTP/ first");
        make(mtp_dir / "best.gguf", 2000);
        in_mtp = discover_drafter_sidecar(mtp_model, shipped, "best");
        require(in_mtp && in_mtp->path == mtp_dir / "MTP/best.gguf", "drafter directory before the logical name beside the model");
        make(mtp_dir / "export/best.gguf", 2000);
        in_mtp = discover_drafter_sidecar(mtp_model, shipped, "best");
        require(in_mtp && in_mtp->path == mtp_dir / "export/best.gguf", "source path before the drafter directory");
        in_mtp = discover_drafter_sidecar(mtp_model, shipped, "");
        require(in_mtp && in_mtp->name == "base" && in_mtp->how == "registry drafter 'base' at MTP/base.gguf",
            "without a preferred name the registry order decides (base at its source path)");
    }

    // Exercise the registry used by Flash Next HIP CLI/HTTP and CUDA HTTP.
    {
        const auto target = dir / "Qwen3.8-Flash-Next";
        const auto checkpoint = target / "model.gguf";
        auto candidates = mtp_drafter_candidates(checkpoint, {"qwen4exp", 48U, 2560U});
        require(candidates.size() == 3U, "the Flash Next shape has three registered drafters");
        for (auto& candidate : candidates) candidate.bytes = 10;  // Tiny files exercise the real path policy.
        const auto& base = candidates.front();
        const auto sibling_file = dir / "Qwen3.8-Flash-Next-mtp" / base.logical_name;
        make(sibling_file, 9);
        require(!discover_drafter_sidecar(checkpoint, candidates, strix::mtp_recommended_draft_profile),
                "wrong-size weights in the sibling directory are refused");
        make(sibling_file, 10);
        auto selected = discover_drafter_sidecar(checkpoint, candidates, strix::mtp_recommended_draft_profile);
        require(selected && selected->path == sibling_file &&
                    selected->how == "registry drafter 'base' by logical name in the drafter sibling directory",
                "the registered base weights load from the sibling directory");
        require(mtp_drafter_candidates(checkpoint, {"qwen35", 48U, 2560U}).empty(),
                "the sibling cannot bypass the target shape check");
        make(target / base.logical_name, 10);
        selected = discover_drafter_sidecar(checkpoint, candidates, strix::mtp_recommended_draft_profile);
        require(selected && selected->path == target / base.logical_name,
                "the model directory beats the sibling for the same profile");
    }

    // Qwen4 route regimes: served discovery keeps table order (qwen4-base first); the single-request route takes
    // qwen4-1207 first when both sit in MTP/, and falls back to the base draft when only it is present.
    {
        const auto target = dir / "Qwen4-35B-A3B";
        const auto checkpoint = target / "model.gguf";
        const strix::session::MtpTargetShape qwen4{"qwen4exp", 40U, 2048U};
        auto served = mtp_drafter_candidates(checkpoint, qwen4);
        auto single = mtp_drafter_candidates(checkpoint, qwen4, nullptr, strix::MtpDraftRegime::single_request);
        require(served.size() == 2U && single.size() == 2U, "the Qwen4 shape has two registered drafters");
        require(served[0].name == "qwen4-base" && served[1].name == "qwen4-1207", "served order is table order");
        require(single[0].name == "qwen4-1207" && single[1].name == "qwen4-base", "single-request order takes 1207 first");
        for (auto* list : {&served, &single})
            for (auto& candidate : *list) candidate.bytes = 10;
        make(target / "MTP" / served[0].logical_name, 10);
        auto picked = discover_drafter_sidecar(checkpoint, single, strix::mtp_recommended_draft_profile);
        require(picked && picked->name == "qwen4-base", "single-request falls back to the base draft when it is alone");
        make(target / "MTP" / served[1].logical_name, 10);
        picked = discover_drafter_sidecar(checkpoint, served, strix::mtp_recommended_draft_profile);
        require(picked && picked->name == "qwen4-base", "served discovery keeps qwen4-base with both drafts present");
        picked = discover_drafter_sidecar(checkpoint, single, strix::mtp_recommended_draft_profile);
        require(picked && picked->name == "qwen4-1207", "single-request discovery takes qwen4-1207 with both present");
        require(!strix::mtp_draft_regime_first("qwen4-1207", strix::MtpDraftRegime::served) &&
                    strix::mtp_draft_regime_first("qwen4-1207", strix::MtpDraftRegime::single_request) &&
                    !strix::mtp_draft_regime_first("qwen4-base", strix::MtpDraftRegime::single_request),
                "regime rule");
        // One route rule for CLI and HTTP: the single-request HTTP route discovers what the CLI discovers.
        using strix::MtpDraftRegime;
        require(strix::mtp_draft_regime_for_route(false, false) == MtpDraftRegime::single_request &&
                    strix::mtp_draft_regime_for_route(true, true) == MtpDraftRegime::single_request &&
                    strix::mtp_draft_regime_for_route(true, false) == MtpDraftRegime::served,
                "CLI and single-request HTTP share the single-request regime; batched HTTP is served");
        auto cli = mtp_drafter_candidates(checkpoint, qwen4, nullptr, strix::mtp_draft_regime_for_route(false, false));
        auto http_single = mtp_drafter_candidates(checkpoint, qwen4, nullptr, strix::mtp_draft_regime_for_route(true, true));
        for (auto* list : {&cli, &http_single})
            for (auto& candidate : *list) candidate.bytes = 10;
        const auto cli_pick = discover_drafter_sidecar(checkpoint, cli, strix::mtp_recommended_draft_profile);
        const auto http_pick = discover_drafter_sidecar(checkpoint, http_single, strix::mtp_recommended_draft_profile);
        require(cli_pick && http_pick && cli_pick->name == http_pick->name && cli_pick->path == http_pick->path,
                "the CLI and a single-request HTTP deployment pick the same drafter from the same directory");
        // Auto-capacity HTTP discovers before the memory fit: with both sidecars the served order names another
        // drafter, which is the condition that pins the served regime (http_drafter_served_pinned).
        auto served_auto = mtp_drafter_candidates(checkpoint, qwen4, nullptr, strix::mtp_draft_regime_for_route(true, false));
        for (auto& candidate : served_auto) candidate.bytes = 10;
        const auto served_pick = discover_drafter_sidecar(checkpoint, served_auto, strix::mtp_recommended_draft_profile);
        require(served_pick && served_pick->name != cli_pick->name,
                "both sidecars: the served and single-request orders differ, so auto capacity must pin its regime");
    }

    // A size-0 registry entry accepts any non-empty file only.
    const std::array<DrafterCandidate, 1> loose{{{"loose", "MTP/loose.gguf", "", 0}}};
    make(dir / "MTP/loose.gguf", 1);
    require(discover_drafter_sidecar(model, loose, "loose").has_value(), "size 0 accepts a non-empty file");
    require(!discover_drafter_sidecar(dir / "sub" / "model.gguf", loose, "loose").has_value(), "another model directory sees nothing");

    const auto line = drafter_discovery_line(found->path, found->how);
    require(line.rfind("mtp: drafter ", 0) == 0 && line.find(found->how) != std::string::npos && line.find('\n') == std::string::npos,
        "one line");
    require(announce_drafter_once(line) && !announce_drafter_once(line), "a line prints once");
    std::cout << "drafter discovery tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "drafter discovery tests failed: " << error.what() << '\n';
    return 1;
}

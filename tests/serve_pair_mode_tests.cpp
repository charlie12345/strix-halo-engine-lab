// strix-serve --pair-mode over every registered family (src/serve/run.cpp). A family whose engine reads the option
// receives it unchanged; every other family is resolved by the shell from its [multi_device] declaration: replica
// starts the ordinary whole-model worker with a receipt, and a form no engine executes is refused by the planner
// before the family sees the launch. Host only: the factories are fixtures, no engine or device is touched.

#include "strix/model_registry.hpp"
#include "strix/pair/mode.hpp"
#include "strix/profile/multi_device.hpp"
#include "strix/serve/run.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace sv = strix::serve;
namespace md = strix::profile::multi_device;
namespace fs = std::filesystem;

int failures = 0;
void require(bool ok, const std::string& what) {
    if (ok) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}
bool contains(std::string_view text, std::string_view needle) { return text.find(needle) != std::string_view::npos; }

struct Outcome {
    int code = -1;
    std::string out, error;
    std::optional<std::vector<std::string>> seen;   // the family arguments, when the launch reached the family
};

Outcome serve(const fs::path& root, const std::string& family, std::vector<std::string> extra) {
    Outcome result;
    sv::ServiceFactories factories;
    sv::ServiceFactory fixture;
    fixture.validate = [&](const sv::ServiceSelection& selection) { result.seen = selection.arguments; };
    fixture.inspect = [](const sv::ServiceSelection&, std::ostream&) {};
    // A service that starts and stops at once: the shell's start path runs, nothing listens.
    fixture.create_scoped = [](const sv::ServiceSelection&, const sv::ServiceFactory::ServeScoped&) { return 0; };
    factories.install(family, std::move(fixture));
    std::vector<std::string> args{"serve", "--registry-root", root.string()};
    args.insert(args.end(), std::make_move_iterator(extra.begin()), std::make_move_iterator(extra.end()));
    std::vector<char*> pointers;
    for (auto& a : args) pointers.push_back(a.data());
    std::ostringstream out, error;
    result.code = sv::run(static_cast<int>(pointers.size()), pointers.data(), factories, out, error);
    result.out = out.str();
    result.error = error.str();
    return result;
}

bool forwarded(const Outcome& o, std::string_view mode) {
    return o.seen && std::ranges::find(*o.seen, "--pair-mode=" + std::string(mode)) != o.seen->end();
}
bool carries_mode(const Outcome& o) { return o.seen && std::ranges::any_of(*o.seen, strix::pair::is_mode_option); }

void every_family(const fs::path& root, bool report) {
    const auto entries = strix::model_registry::load((root / "models/registry.toml").string());
    std::set<std::string> families, engine_resolved, shell_replica, shell_refused;
    for (const auto& entry : entries) {
        families.insert(entry.family);
        const auto description = strix::model_description::load((root / entry.description).string());
        const auto policy = md::parse_policy(description);
        const bool engine = entry.family == "qwen" || entry.family == "deepseek41";
        const bool replica = policy.forms.contains(md::Form::replica);
        const std::vector<std::string> base{"--model", entry.id, "--asset", "model.bin"};
        const auto with = [&](std::initializer_list<std::string> more) {
            auto args = base;
            args.insert(args.end(), more);
            return serve(root, entry.family, std::move(args));
        };
        const auto plain = with({});
        require(plain.code == 0 && plain.seen && !carries_mode(plain), entry.id + ": a launch without --pair-mode is untouched");

        for (const std::string mode : {"auto", "replica", "split", "disaggregate"}) {
            const auto o = with({"--pair-mode", mode});
            if (report)
                std::cout << entry.id << '\t' << entry.family << '\t' << mode << '\t' << o.code << '\t'
                          << (o.seen ? "family" : "shell") << '\t' << o.error << o.out;
            const auto label = entry.id + " --pair-mode " + mode;
            if (engine) {
                // Incumbent route: the engine's own ledger decides; the shell adds exactly the option and no receipt.
                require(o.code == 0 && forwarded(o, mode) && !contains(o.out, "pair-mode {"), label + ": forwarded to the engine");
                require(o.seen && plain.seen && o.seen->size() == plain.seen->size() + 1U, label + ": nothing else changes");
                engine_resolved.insert(entry.family);
                continue;
            }
            require(!carries_mode(o), label + ": an engine that does not read the option never receives it");
            if (mode == "auto" || mode == "replica") {
                if (replica) {
                    require(o.code == 0 && o.seen && *o.seen == *plain.seen, label + ": the worker launch is the plain whole-model launch");
                    require(contains(o.out, "pair-mode {\"schema\":\"strix-pair-mode/v1\"") &&
                            contains(o.out, "\"requested\":\"" + mode + "\"") && contains(o.out, "\"effective\":\"replica\"") &&
                            contains(o.out, "\"resolved_by\":\"strix-serve\"") &&
                            contains(o.out, "\"family\":\"" + entry.family + "\""), label + ": receipt");
                    shell_replica.insert(entry.family);
                } else {
                    require(o.code == 2 && !o.seen && contains(o.error, "family '" + entry.family + "'") &&
                            contains(o.error, "declares no replica form"), label + ": refused by name, before the family");
                    shell_refused.insert(entry.family);
                }
                // Inspection never prints a receipt into the configuration stream.
                const auto print = with({"--pair-mode", mode, "--print-effective-config"});
                require(!contains(print.out, "pair-mode {"), label + ": no receipt under inspection");
            } else {
                // No engine outside the two above executes a split or the hand-off today: the planner says so, or
                // the model declares no such form. Either way the family is never started.
                require(o.code == 2 && !o.seen, label + ": refused before the family");
                require(contains(o.error, "declares no") || contains(o.error, "multi_device"), label + ": reason names the declaration or the planner rule");
            }
        }
        // The shared option rules hold for every family.
        require(with({"--pair-mode", "replica", "--placement", "single"}).code == 2 &&
                with({"--pair-mode", "replica", "--device-count", "2"}).code == 2, entry.id + ": --pair-mode selects placement");
        const auto cuda = with({"--pair-mode", "replica", "--backend", "cuda"});
        require(cuda.code == 2 && contains(cuda.error, "--pair-mode requires the native HIP route"), entry.id + ": HIP only");
        require(with({"--pair-mode", "replica", "--pair-mode", "auto"}).code == 2, entry.id + ": duplicate option");
        if (!engine)
            require(serve(root, entry.family, {"--model", entry.id, "--asset", "model.bin", "--pair-mode", "replica", "--",
                                               "--pair-mode=split"}).code == 2, entry.id + ": the option is not smuggled past the shell");
    }
    require(families.size() >= 8U, "the registry lists every family");
    require(engine_resolved == std::set<std::string>{"deepseek41", "qwen"}, "the two engine-resolved families");
    require(!shell_replica.empty(), "the shell resolves replica for families that declare it");
    std::set<std::string> covered = engine_resolved;
    covered.insert(shell_replica.begin(), shell_replica.end());
    covered.insert(shell_refused.begin(), shell_refused.end());
    require(covered == families, "every registered family has a defined --pair-mode outcome");
    if (report) {
        std::cout << "shell replica:";
        for (const auto& f : shell_replica) std::cout << ' ' << f;
        std::cout << "\nrefused (no replica form):";
        for (const auto& f : shell_refused) std::cout << ' ' << f;
        std::cout << '\n';
    }
}

void no_asset_is_refused(const fs::path& root) {
    const auto entries = strix::model_registry::load((root / "models/registry.toml").string());
    const auto o = serve(root, entries.front().family, {"--model", entries.front().id, "--pair-mode", "replica"});
    require(o.code == 2 && contains(o.error, "--pair-mode requires an engine asset"), "an asset is required");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: strix-serve-pair-mode-tests SOURCE_ROOT [--report]\n";
        return 2;
    }
    try {
        every_family(argv[1], argc > 2);
        no_asset_is_refused(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << "serve_pair_mode_tests: " << e.what() << '\n';
        return 1;
    }
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "serve pair mode: every registered family passed\n";
    return 0;
}

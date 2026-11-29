// LoopPlan, the [loop] model section, the multi-valued lever rule, the quality tier and the --loop resolver.
//   strix-loop-plan-tests SOURCE_DIR
#include "strix/cli/cli.hpp"
#include "strix/core/loop_spec.hpp"
#include "strix/lever.hpp"
#include "strix/model_description.hpp"
#include "strix/profile/loop.hpp"
#include "strix/profile/model_preset.hpp"
#include "core/looped_layers.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace core = strix::core;
namespace loop = strix::profile::loop;
namespace md = strix::model_description;
using strix::profile::Name;

int failures = 0;

void check(bool condition, std::string_view what) {
    if (!condition) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

void refuses(std::string_view what, std::string_view needle, const std::function<void()>& run) {
    try {
        run();
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find(needle) == std::string_view::npos)
            std::cerr << "FAIL " << what << ": " << error.what() << '\n', ++failures;
        return;
    }
    std::cerr << "FAIL " << what << ": accepted\n";
    ++failures;
}

// The compile-time native loop and the run-time plan agree visit by visit and slot by slot.
using Mini = core::LoopedLayers<24, 6, 18, 3>;
static_assert(Mini::visits == 48 && Mini::core_width == 12 && Mini::core_end_visit == 42);
static_assert(Mini::state_slot(6, 2) == 30 && Mini::state_slot(18, 0) == 42 && Mini::state_slot(5, 0) == 5);
static_assert(Mini::valid_visit({7, 1, 19}) && !Mini::valid_visit({7, 0, 19}));

// The reference rules of LoopedLayers before it delegated to LoopPlan (kept verbatim as the oracle).
constexpr unsigned legacy_slot(unsigned layer, unsigned pass) {
    constexpr unsigned first = 6, end = 18, passes = 3, width = 12;
    if (layer >= first && layer < end) return layer + pass * width;
    return layer < first ? layer : layer + (passes - 1U) * width;
}
constexpr core::LayerVisit legacy_visit(unsigned ordinal) {
    constexpr unsigned first = 6, end = 18, width = 12, core_end = first + 3 * width;
    unsigned layer = ordinal, pass = 0;
    if (ordinal >= core_end) layer = end + ordinal - core_end;
    else if (ordinal >= first) { layer = first + (ordinal - first) % width; pass = (ordinal - first) / width; }
    return {layer, pass, ordinal};
}

void plan() {
    const auto schedule = Mini::schedule();
    const core::LoopPlan runtime{24, 6, 18, 3};
    const auto visits = runtime.schedule();
    check(visits.size() == schedule.size(), "visit count");
    for (unsigned i = 0; i < visits.size(); ++i) {
        const auto old = legacy_visit(i);
        check(visits[i].physical_layer == old.physical_layer && visits[i].pass == old.pass &&
              visits[i].logical_layer == i, "visit identity");
        check(schedule[i].physical_layer == old.physical_layer && schedule[i].pass == old.pass, "compile-time visit");
        check(runtime.state_slot(old.physical_layer, old.pass) == legacy_slot(old.physical_layer, old.pass),
              "per-pass state slot");
    }
    check(runtime.order() == "0..5, (6..17)*3, 18..23", "order string");
    check(core::LoopPlan::flat(64).order() == "0..63" && core::LoopPlan::flat(64).visits() == 64, "flat plan");
    check(core::LoopPlan{4, 0, 4, 2}.order() == "(0..3)*2", "whole-trunk loop");
    core::LoopPlan shared{64, 24, 40, 3, core::LoopKv::shared_first, core::LoopState::snapshot_restore};
    check(shared.visits() == 96 && shared.state_slots() == 64 && shared.state_slot(30, 2) == 30, "shared_first slots");
    check(!core::LoopPlan{24, 6, 25, 3}.valid() && core::LoopPlan{24, 6, 18, 3}.valid(), "plan validity");
    bool threw = false;
    try { (void)runtime.state_slot(5, 1); } catch (const std::out_of_range&) { threw = true; }
    check(threw, "a prelude layer has one pass");
}

md::ModelDescription model(std::string_view tail) {
    return md::parse("schema = \"strix-model/v1\"\nname = \"fixture\"\n[dims]\nlayers = 24\n" + std::string(tail));
}

void spec() {
    const auto s = core::loop_spec(model("[loop]\nfirst = 6\nlast = 17\npasses_native = 3\npasses_max = 3\n"));
    check(s.declared && s.native().order() == "0..5, (6..17)*3, 18..23", "spec native order");
    const auto adaptive = core::loop_spec(model(
        "[loop]\nfirst = 8\nlast = 15\npasses_max = 4\npasses_default = 3\nkv = \"shared_first\"\n"
        "gdn_state = \"snapshot_restore\"\nexit_rule = \"extrapolate\"\nomega = 0.15\n"
        "[loop.adapter]\nfile = \"loop-adapter.safetensors\"\n"
        "[loop.drafter]\nfile = \"loop-mtp.safetensors\"\npasses = [3]\n"));
    check(adaptive.passes_native == 1 && adaptive.native().visits() == 24, "stock model native depth");
    check(adaptive.plan(3).visits() == 40 && adaptive.plan(3).kv == core::LoopKv::shared_first, "adaptive plan");
    check(adaptive.adapter == "loop-adapter.safetensors" && adaptive.drafter_covers(3) && !adaptive.drafter_covers(2),
          "sidecars");
    check(!core::loop_spec(model("")).declared, "absent [loop]");
    refuses("depth over max", "outside 1..4", [&] { (void)adaptive.plan(5); });
    refuses("unknown key", "loop.passes: unknown field", [] {
        (void)core::loop_spec(model("[loop]\nfirst = 6\nlast = 17\npasses = 3\npasses_max = 3\n")); });
    refuses("omega without extrapolate", "loop.omega", [] {
        (void)core::loop_spec(model("[loop]\nfirst = 6\nlast = 17\npasses_max = 3\nomega = 0.1\n")); });
    refuses("per_pass KV with snapshot state", "loop.gdn_state", [] {
        (void)core::loop_spec(model("[loop]\nfirst = 6\nlast = 17\npasses_max = 3\ngdn_state = \"snapshot_restore\"\n")); });
    refuses("adapter path", "beside the checkpoint", [] {
        (void)core::loop_spec(model("[loop]\nfirst = 6\nlast = 17\npasses_max = 3\n[loop.adapter]\nfile = \"a/b\"\n")); });
}

constexpr std::array<std::string_view, 2> kWords{"off", "auto"};
constexpr strix::lever::ValueDecl kRow{"probe", "STRIX_LOOP_PROBE", "--probe", kWords, 1, 8, "off", "test"};
static_assert(strix::lever::valid_value_decl(kRow));
static_assert(!strix::lever::valid_value_decl({"probe", "LOOP", "--probe", kWords, 1, 8, "off", ""}));
static_assert(!strix::lever::valid_value_decl({"probe", "STRIX_P", "--probe", kWords, 1, 8, "on", ""}));

void value_lever() {
    using strix::lever::ValueOrigin;
    const auto v = strix::lever::resolve_value(kRow, "3", "auto", "off");
    check(v.numeric && v.number == 3 && v.origin == ValueOrigin::option, "option wins");
    const auto e = strix::lever::resolve_value(kRow, nullptr, "auto", "2");
    check(!e.numeric && e.word == "auto" && e.origin == ValueOrigin::environment, "environment over profile");
    const auto p = strix::lever::resolve_value(kRow, "", "", "2");
    check(p.number == 2 && p.origin == ValueOrigin::profile, "profile over builtin");
    const auto b = strix::lever::resolve_value(kRow, nullptr, nullptr);
    check(b.word == "off" && b.origin == ValueOrigin::builtin, "builtin");
    for (const char* bad : {"0", "9", "03", "-1", "on", "1.5", " 2"})
        refuses("value parser", "expected off|auto|1..8", [&] { (void)strix::lever::resolve_value(kRow, bad, nullptr); });
    refuses("environment named", "STRIX_LOOP_PROBE=x", [] { (void)strix::lever::resolve_value(kRow, nullptr, "x"); });
}

void resolver() {
    const auto ink = core::loop_spec(model("[loop]\nfirst = 6\nlast = 17\npasses_native = 3\npasses_max = 3\n"));
    const auto qwen = core::loop_spec(model("[loop]\nfirst = 8\nlast = 15\npasses_max = 4\npasses_default = 3\n"));
    const core::LoopSpec none = core::loop_spec(model(""));
    for (const Name tier : {Name::standard, Name::fast, Name::turbo, Name::quality}) {
        // off / unset keep the native schedule under every tier and for every model.
        for (const auto* s : {&ink, &qwen, &none}) {
            const auto d = loop::resolve(*s, tier, nullptr, nullptr);
            check(!d.changes_schedule() || tier == Name::quality, "unset is native outside quality");
            check(!loop::resolve(*s, tier, "off", nullptr).changes_schedule(), "off is native");
            check(!loop::resolve(*s, tier, nullptr, "off").changes_schedule(), "env off is native");
        }
        check(loop::resolve(ink, tier, "3", nullptr).passes == 3, "Inkling explicit native depth");
        refuses("Inkling depth over max", "outside 1..3", [&] { (void)loop::resolve(ink, tier, "4", nullptr); });
        refuses("stock model without [loop]", "declares no [loop]", [&] { (void)loop::resolve(none, tier, "2", nullptr); });
        check(loop::resolve(none, tier, "1", nullptr).passes == 1, "depth 1 without [loop]");
        // CLI = server = environment: one parser and one rule, whichever source carries the value.
        for (const char* text : {"off", "auto", "1", "2", "4"}) {
            const auto a = loop::resolve(qwen, tier, text, nullptr);
            const auto b = loop::resolve(qwen, tier, nullptr, text);
            check(a.passes == b.passes && a.value.word == b.value.word && a.plan.order() == b.plan.order(),
                  "option/environment parity");
        }
    }
    check(loop::resolve(qwen, Name::quality, nullptr, nullptr).passes == 3, "quality: auto = passes_default");
    check(loop::resolve(qwen, Name::quality, nullptr, nullptr, "2").passes == 2, "quality preset cell");
    check(loop::resolve(qwen, Name::fast, nullptr, nullptr, "2").passes == 1, "preset cell is quality-only");
    check(loop::resolve(qwen, Name::fast, "auto", nullptr).passes == 1, "auto outside quality");
    check(loop::resolve(ink, Name::quality, nullptr, nullptr).passes == 3, "Inkling quality keeps native");
    check(loop::resolve(qwen, Name::fast, "3", nullptr).plan.order() == "0..7, (8..15)*3, 16..23", "explicit plan");
    refuses("launch admission", "no engine executes", [&] { loop::admit(loop::resolve(qwen, Name::fast, "3", nullptr)); });
    loop::admit(loop::resolve(ink, Name::fast, "3", nullptr));
    check(!loop::resolve(qwen, Name::fast, nullptr, nullptr).reported(), "default decisions are not reported");
    check(loop::resolve(qwen, Name::quality, nullptr, nullptr).reported(), "quality decisions are reported");
}

void tiers() {
    check(strix::profile::parse_tier("quality") == Name::quality, "quality tier parses");
    refuses("unknown tier", "exact, fast, quality or turbo", [] { (void)strix::profile::parse_tier("best"); });
    const auto base = std::string("[loop]\nfirst = 8\nlast = 15\npasses_max = 4\npasses_default = 3\n"
                                  "[presets]\ndefault = \"exact\"\n[presets.exact]\n[presets.fast]\nlevers = \"fast\"\n");
    refuses("default cannot be quality", "presets.default cannot select quality", [] {
        (void)strix::profile::model_default_tier(model("[presets]\ndefault = \"quality\"\n[presets.quality]\nlevers = \"fast\"\n")); });
    refuses("quality needs its preset", "declares no quality profile",
            [&] { (void)strix::profile::resolve_model_preset(model(base), Name::quality, "hip"); });
    refuses("quality needs [loop]", "requires a [loop] section", [] {
        (void)strix::profile::resolve_model_preset(
            model("[presets]\ndefault = \"exact\"\n[presets.exact]\n[presets.quality]\nlevers = \"fast\"\n"),
            Name::quality, "hip"); });
    refuses("quality never selects turbo", "levers must be exact or fast", [&] {
        (void)strix::profile::resolve_model_preset(model(base + "[presets.quality]\nlevers = \"turbo\"\n"), Name::quality,
                                                   "hip"); });
    const auto description = model(base + "[presets.quality]\nlevers = \"fast\"\nloop = \"2\"\n");
    const auto preset = strix::profile::resolve_model_preset(description, Name::quality, "hip");
    check(preset.levers == Name::fast && preset.loop == "2", "quality = base tier + loop cell");
    std::vector<std::string> args;
    preset.append_options(args);
    check(args.size() >= 2 && args[0] == "--profile" && args[1] == "fast", "engines receive the base tier");
    check(loop::launch(&description, Name::quality, "").passes == 2, "launcher reads presets.quality.loop");
    check(loop::launch(&description, std::nullopt, "").passes == 1, "default tier keeps native depth");
    check(loop::launch(nullptr, std::nullopt, "1").passes == 1, "no description: depth 1");
    // The CLI parses --loop with the same parser.
    const auto request = strix::cli::parse({"run", "fixture", "--loop", "auto", "--profile", "quality"});
    check(request.loop == "auto" && request.profile == Name::quality, "strix run --loop");
    refuses("strix run --loop bad", "--loop=fast: expected", [] { (void)strix::cli::parse({"run", "fixture", "--loop", "fast"}); });
}

// Every shipped model: default and off keep the native schedule; Inkling keeps its trained 3 passes.
void models(const std::filesystem::path& root) {
    unsigned seen = 0;
    for (const auto& entry : std::filesystem::directory_iterator(root / "models")) {
        if (entry.path().extension() != ".toml" || entry.path().filename() == "registry.toml") continue;
        const auto description = md::load(entry.path().string());
        if (!description.find("schema")) continue;
        ++seen;
        const auto s = core::loop_spec(description);
        const auto d = loop::launch(&description, std::nullopt, "");
        check(!d.changes_schedule() && !d.reported(), "default run keeps the native schedule");
        check(!loop::launch(&description, std::nullopt, "off").changes_schedule(), "off keeps the native schedule");
        if (const auto* def = description.find("presets.default"))
            check(std::get<std::string>(def->data) != "quality", "no model defaults to quality");
        if (entry.path().filename() == "inkling2-mini.toml")
            check(s.declared && s.native().order() == "0..5, (6..17)*3, 18..23" && d.passes == 3, "Inkling native loop");
        else if (entry.path().filename() == "qwen3.8-27b.toml")
            check(s.declared && s.passes_native == 1 && s.native().order() == "0..63" && d.passes == 1 &&
                      s.plan(4).order() == "0..23, (24..39)*4, 40..63" && s.adapter == "ckpt_200.safetensors" &&
                      s.adapter_trained_passes == 4 && s.adapter_lora_alpha == 32 && s.adapter_omega == 0.15 &&
                      s.adapter_omega_min_passes == 3 && s.drafter_covers(4) && !s.drafter_covers(3),
                  "Qwen 27B: flat native, optional adapter loop 24..39");
        else
            check(!s.declared, "only Inkling and Qwen 27B declare [loop] today");
    }
    check(seen >= 8, "model specs found");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        plan();
        spec();
        value_lever();
        resolver();
        tiers();
        if (argc > 1) models(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << "FAIL unexpected: " << error.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::puts("PASS loop plan, [loop] spec, value levers, quality tier, --loop resolver");
    return 0;
}

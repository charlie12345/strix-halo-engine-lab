// The executable TOML specs (models/spec/*.toml) lower completely onto the HIP catalogue: every declared stage of
// hy4-flash and inkling2-mini resolves to a gfx1151 row bound to an existing shared launcher, a fused call or an
// executor command; the inkling2 spec keeps the stage graph of its host parity fixture; the models name their spec.
#include "exec/executor_hip.hpp"
#include "exec/hip_binders_inkling2.hpp"
#include "exec/hip_stage_binders.hpp"
#include "strix/exec/compiler.hpp"
#include "strix/graph/launch_plan.hpp"
#include "strix/exec/lowering.hpp"
#include "strix/model_description.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ex = strix::exec;
namespace gr = strix::graph;
namespace md = strix::model_description;
namespace fs = std::filesystem;

void check(bool ok, std::string_view what) {
    if (!ok) throw std::runtime_error(std::string(what));
}

gr::ModelDecl load(const fs::path& root, const fs::path& file) {
    return gr::inspect_model_decl(md::load(file.string(), md::TableSyntax::root_array_tables),
                                  gr::ModelDeclOptions{root / "data/graph/templates"});
}

std::size_t lowered(const fs::path& root, std::string_view name, std::size_t min_rows) {
    const auto decl = load(root, root / "models/spec" / (std::string(name) + ".toml"));
    const auto lowering = ex::lower(decl, ex::Backend::hip, strix::device::ArchMask::gfx1151);
    for (const auto& miss : lowering.missing) std::cerr << "  missing " << miss << '\n';
    check(lowering.complete(), std::string(name) + ": every stage must resolve to a HIP catalogue row");
    std::size_t entries = 0, fused = 0, native = 0;
    for (const auto& s : lowering.stages) {
        if (s.kind == ex::LowerKind::fused) { ++fused; continue; }
        if (s.kind == ex::LowerKind::native) { ++native; continue; }
        ++entries;
        check(s.entry && (s.entry->arch & strix::device::ArchMask::gfx1151) != strix::device::ArchMask::none,
              s.stage + ": row is not a gfx1151 row");
        check(s.entry->exact == strix::lever::Exactness::bitwise, s.stage + ": EXACT spec bound a bit-changing row");
        check(fs::exists(root / std::string(s.entry->launcher->source)), s.stage + ": launcher source missing");
    }
    check(entries >= min_rows, std::string(name) + ": too few bound rows");
    // A binder per resolved launcher makes the spec compilable; none leaves every non-fused stage unbound.
    std::vector<ex::HipStageBinder> binders;
    const auto noop = [](const ex::LaunchBindingRequest&, const ex::LoweredStage&) { return ex::KernelBinding{}; };
    for (const auto& s : lowering.stages) {
        if (s.kind == ex::LowerKind::entry) binders.push_back({s.entry->launcher->symbol, s.entry->launcher->mode, noop});
        if (s.kind == ex::LowerKind::native)
            binders.push_back({"native", s.op == gr::Op::copy ? "copy" : s.op == gr::Op::clear ? "clear" : "upload", noop});
    }
    check(ex::unbound_stages(lowering, {}).size() == entries + native, "unbound count without binders");
    check(ex::unbound_stages(lowering, binders).empty(), "every lowered stage has a binder");
    (void)ex::hip_stage_resolver(lowering, binders);
    // The production binder sets (hip_binders_hy4.hip, hip_binders_inkling2.cpp) serve every lowered stage, and only those.
    {
        const auto table = name == "hy4-flash" ? ex::hy4_binder_launchers() : ex::inkling2_binder_launchers();
        const auto unbound = ex::unbound_stages(lowering, ex::name_only_binders(table));
        for (const auto& u : unbound) std::cerr << "  unbound " << u << '\n';
        check(unbound.empty(), std::string(name) + ": every lowered stage has a production binder");
        for (const auto& n : table) {
            const bool used = std::ranges::any_of(lowering.stages, [&](const ex::LoweredStage& s) {
                if (s.kind == ex::LowerKind::native)
                    return n.symbol == "native" && n.mode == (s.op == gr::Op::copy ? "copy" : s.op == gr::Op::clear ? "clear" : "upload");
                return s.entry && s.entry->launcher->symbol == n.symbol && s.entry->launcher->mode == n.mode;
            });
            check(used, std::string(name) + ": binder table row " + std::string(n.symbol) + "/" + std::string(n.mode) + " serves no stage");
        }
    }
    if (::strix::levers::raw("TOMLEXEC_ROWS"))
        for (const auto& s : lowering.stages)
            if (s.kind == ex::LowerKind::entry)
                std::cout << "ROW " << name << " " << s.stage << " " << s.entry->launcher->symbol << " " << s.entry->launcher->mode << '\n';
    std::cout << "TOMLEXEC " << name << ": " << lowering.stages.size() << " stage keys -> " << entries
              << " HIP rows, " << fused << " fused, " << native << " executor commands\n";
    return entries;
}

// Records the production calls the inkling2 spec program issues (Inkling2StepCalls), in program order.
struct Recorder final : ex::Inkling2StepCalls {
    std::vector<std::string> log;
    void note(std::string_view what, ex::Inkling2Visit v) {
        log.push_back(std::string(what) + (v.layer >= 0 ? " " + std::to_string(v.layer) + "." + std::to_string(v.pass) : ""));
    }
    void embed(const ex::HipStepHost&) override { note("embed", {}); }
    void copy(ex::Inkling2Copy what, ex::Inkling2Visit v) override {
        constexpr std::string_view names[] = {"save_core_entry", "restore_core_entry", "capture_boundary", "save_block"};
        note(names[static_cast<unsigned>(what)], v);
    }
    void attention_input(ex::Inkling2Visit v) override { note("attention_input", v); }
    void attention(ex::Inkling2Visit v) override { note("attention", v); }
    void moe(ex::Inkling2Visit v) override { note("moe", v); }
    void capture_bank(ex::Inkling2Visit v) override { note("capture_bank", v); }
    void final_norm() override { note("final_norm", {}); }
    void head(const ex::HipStepHost&) override { note("head", {}); }
    void pick(ex::HipStepOut* out) override { note("pick", {}); out->id = 7U; }
};

// The inkling2 plan binds with the production binders into one launch per production call, and running the launches
// issues the calls of the resident forward's walk in its order (run / run_layer over the physical layers: today's
// stage graph has no pass > 0 visit, F2).
void inkling2_program(const fs::path& root) {
    const auto decl = load(root, root / "models/spec/inkling2-mini.toml");
    const auto lowering = ex::lower(decl, ex::Backend::hip, strix::device::ArchMask::gfx1151);
    Recorder calls;
    ex::HipStepHost step;
    ex::HipStepOut out{};
    ex::HipBindContext ctx;
    ctx.step = &step;
    ctx.step_output = &out;
    const ex::Inkling2BindState state{&calls};
    const auto& g = decl.graphs().front().stages;
    const auto plan = gr::launch_plan(g, 0U, 1U, gr::FusionPolicy{});
    // F2 (u-tomlhip3 REPORT): the stage graph expands physical layers with pass-0 traits, so the pass > 0 stages are
    // active on no layer and the Compiler refuses the declaration. Pinned here: this check flips when visits expand.
    bool refused = false;
    try {
        ex::Compiler compiler(g, [](const ex::ProgramKey&, const gr::Instance&) { return ex::BufferLayout{ex::BufferStorage::arena, 16U, 0U}; },
                              ex::hip_stage_resolver(lowering, ex::inkling2_stage_binders(ctx, state)));
        (void)compiler.compile(ex::ProgramKey{}, plan);
    } catch (const std::invalid_argument& e) {
        refused = std::string_view(e.what()).find("restore_core_entry") != std::string_view::npos;
    }
    check(refused, "inkling2: the compiler still refuses the looped declaration (F2); update this test when visits expand");
    // Bind every planned launch through the production resolver and run it (the arena plays no part: the walk owns
    // the images).
    const auto resolve = ex::hip_stage_resolver(lowering, ex::inkling2_stage_binders(ctx, state));
    const ex::ProgramKey key{};
    std::size_t launches = 0;
    for (std::uint32_t i = 0; i < plan.launches.size(); ++i) {
        ex::BoundLaunch bound;
        bound.kernels = plan.launches[i].kernels;
        for (const auto stage : plan.launches[i].stages)
            bound.stages.push_back({stage, {ex::no_buffer, ex::no_buffer, ex::no_buffer, ex::no_buffer}, ex::no_buffer});
        const auto k = resolve({key, plan, i, bound, {}});
        check(k.fn != nullptr && k.predicted.launches == bound.kernels, "inkling2: every launch is a bound production call");
        k.fn(k.args, ex::Grid{}, nullptr);
        ++launches;
    }
    std::vector<std::string> expected{"embed"};
    for (std::int32_t l = 0; l < static_cast<std::int32_t>(g.layers.size()); ++l) {
        const auto at = [&](std::string_view what) { expected.push_back(std::string(what) + " " + std::to_string(l) + ".0"); };
        if (l == 6) at("save_core_entry");
        if (l == 12) at("capture_boundary");
        at("attention_input");
        at("attention");
        if (l % 6 == 0) at("save_block");
        at("moe");
        if (l == 17) at("capture_bank");
    }
    for (const std::string_view tail : {"final_norm", "head", "pick"}) expected.emplace_back(tail);
    if (calls.log != expected) {
        for (std::size_t i = 0; i < std::max(calls.log.size(), expected.size()); ++i)
            std::cerr << "  " << (i < calls.log.size() ? calls.log[i] : "-") << " | " << (i < expected.size() ? expected[i] : "-") << '\n';
        check(false, "inkling2: the spec program issues the production calls in the walk's order");
    }
    check(out.id == 7U, "inkling2: the pick writes the executor output");
    std::cout << "TOMLEXEC inkling2 program: " << launches << " launches = production calls\n";
}

// The spec adds entries, fused calls and the greedy pick; the graph itself is the parity fixture's.
void same_graph(const fs::path& root) {
    const auto fixture = load(root, root / "tests/data/model_decl/inkling2-mini.toml");
    const auto spec = load(root, root / "models/spec/inkling2-mini.toml");
    const auto tables = [](const gr::StageGraph& g) { return std::array{g.before, g.layer, g.after}; };
    const auto a = tables(fixture.stages), b = tables(spec.stages);
    for (std::size_t t = 0; t < a.size(); ++t) {
        check(b[t].size() == a[t].size() + (t == 2 ? 1U : 0U), "inkling2 spec table size drifted from the fixture");
        for (std::size_t i = 0; i < a[t].size(); ++i) {
            const auto &x = a[t][i], &y = b[t][i];
            bool same = x.id == y.id && x.op == y.op && x.form == y.form && x.out == y.out &&
                        x.operand.tensor == y.operand.tensor && x.operand.rows == y.operand.rows &&
                        x.operand.cols == y.operand.cols && x.when_all == y.when_all && x.when_none == y.when_none;
            for (std::size_t p = 0; p < std::size(x.in); ++p) same = same && x.in[p] == y.in[p];
            check(same, "inkling2 spec stage drifted from the fixture: " + std::string(x.id));
        }
    }
    check(b[2].back().op == gr::Op::argmax, "inkling2 spec ends with the greedy pick");
    check(fixture.stages.layers == spec.stages.layers, "inkling2 spec layer traits drifted from the fixture");
}

void models_name_their_spec(const fs::path& root) {
    for (const std::string_view name : {"hy4-flash", "inkling2-mini"}) {
        const auto desc = md::load((root / "models" / (std::string(name) + ".toml")).string());
        const auto* spec = desc.find("exec.spec");
        const auto* text = spec ? std::get_if<std::string>(&spec->data) : nullptr;
        check(text && *text == "spec/" + std::string(name) + ".toml" && fs::exists(root / "models" / *text),
              std::string(name) + ": [exec] spec must name models/spec/<model>.toml");
    }
}

} // namespace

int main(int argc, char** argv) try {
    check(argc == 2, "expected the source root");
    const fs::path root(argv[1]);
    (void)lowered(root, "hy4-flash", 30);
    (void)lowered(root, "inkling2-mini", 7);
    inkling2_program(root);
    same_graph(root);
    models_name_their_spec(root);
    std::cout << "TOMLEXEC PASS hy4 + inkling2 specs lower onto the HIP catalogue\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "TOMLEXEC FAIL " << error.what() << '\n';
    return 1;
}

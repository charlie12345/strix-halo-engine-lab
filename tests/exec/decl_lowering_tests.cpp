// The executable TOML specs (models/spec/*.toml) lower completely onto the HIP catalogue: every declared stage of
// hy4-flash and inkling2-mini resolves to a gfx1151 row bound to an existing shared launcher, a fused call or an
// executor command; the inkling2 spec keeps the stage graph of its host parity fixture; the models name their spec.
#include "exec/executor_hip.hpp"
#include "exec/hip_stage_binders.hpp"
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
    // hy4-flash: the production binder set (hip_binders_hy4.hip) serves every lowered stage, and only those.
    if (name == "hy4-flash") {
        const auto table = ex::hy4_binder_launchers();
        const auto unbound = ex::unbound_stages(lowering, ex::name_only_binders(table));
        for (const auto& u : unbound) std::cerr << "  unbound " << u << '\n';
        check(unbound.empty(), "hy4-flash: every lowered stage has a production binder");
        for (const auto& n : table) {
            const bool used = std::ranges::any_of(lowering.stages, [&](const ex::LoweredStage& s) {
                if (s.kind == ex::LowerKind::native)
                    return n.symbol == "native" && n.mode == (s.op == gr::Op::copy ? "copy" : s.op == gr::Op::clear ? "clear" : "upload");
                return s.entry && s.entry->launcher->symbol == n.symbol && s.entry->launcher->mode == n.mode;
            });
            check(used, "hy4-flash: binder table row " + std::string(n.symbol) + "/" + std::string(n.mode) + " serves no stage");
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
    (void)lowered(root, "inkling2-mini", 15);
    same_graph(root);
    models_name_their_spec(root);
    std::cout << "TOMLEXEC PASS hy4 + inkling2 specs lower onto the HIP catalogue\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "TOMLEXEC FAIL " << error.what() << '\n';
    return 1;
}

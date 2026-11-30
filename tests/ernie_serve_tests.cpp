// ERNIE serve binding (host only, no device): the strix-serve shell selects the ernie factory (--list-models, --inspect,
// --family-inspect, --print-effective-config, create refused without a device binding or without the rank options);
// ONE RESOLVER parity (the native rank's option parser and the service's family arguments give the same Settings and a
// byte-identical effective config); the follower role runs the loader's follow loop through the shared shell and receives
// the parsed options; the leader refuses incomplete assets. EXACT: one request through the shared server (CohortOwner:
// queue + CohortSession over the engine backend) gives the ids of the command line path (pair::generate's CohortDecoder
// with pair::cohort_config) on a host pair-slot fixture, with and without lone-lane speculation.
#include "ernie/serve/session_service.hpp"
#include "strix/ernie/pair_speculation.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <span>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace sv = strix::serve;
namespace e = strix::ernie::serve_engine;
namespace pr = strix::ernie::pair;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Invocation { int code; std::string out, error; };
Invocation invoke(std::vector<std::string> args, const sv::ServiceFactories& factories) {
    std::vector<char*> pointers;
    for (auto& s : args) pointers.push_back(s.data());
    std::ostringstream out, error;
    const int code = sv::run(static_cast<int>(pointers.size()), pointers.data(), factories, out, error);
    return {code, out.str(), error.str()};
}

void write(const std::filesystem::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f << text;
    check(bool(f), "write " + p.string());
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void shell_tests(const std::filesystem::path& root) {
    std::filesystem::create_directories(root / "models");
    write(root / "models" / "registry.toml",
          "schema = \"strix-registry/v1\"\n\n[models.ernie_5_5_flash_preview]\nname = \"ernie-5.5-flash-preview\"\n"
          "description = \"models/ernie-5.5-flash-preview.toml\"\nfamily = \"ernie\"\ncmake = \"\"\nprofile_tag = \"ernie\"\n"
          "allow_pending_env = \"\"\ndefaults = []\napps = []\nadapter = []\n");
    write(root / "models" / "ernie-5.5-flash-preview.toml", "name = \"ernie-5.5-flash-preview\"\nschema = \"strix-model/v1\"\n");
    const std::string r = root.string();
    const std::string model = "ernie-5.5-flash-preview";

    // No device binding: host inspection works, create is refused.
    sv::ServiceFactories host;
    e::install_session_service(host, {});
    const auto list = invoke({"serve", "--registry-root", r, "--list-models"}, host);
    check(list.code == 0 && contains(list.out, "ernie_5_5_flash_preview\t" + model + "\ternie\tbuilt"), "list-models: " + list.out + list.error);
    const auto inspect = invoke({"serve", "--registry-root", r, "--model", model, "--inspect"}, host);
    check(inspect.code == 0 && contains(inspect.out, "built"), "inspect: " + inspect.out + inspect.error);
    const auto family = invoke({"serve", "--registry-root", r, "--model", model, "--family-inspect", "--", "--max-tokens", "512",
                                "--rank", "0", "--model", "/rank0"}, host);
    check(family.code == 0 && contains(family.out, "\"max_tokens\":{\"value\":512,\"origin\":\"cli\"}") &&
              contains(family.out, "\"http_slots\":{\"value\":8,\"origin\":\"builtin\"}") &&
              contains(family.out, "\"draft\":{\"value\":\"auto\",\"origin\":\"model\"}") &&
              contains(family.out, "\"context_positions\":16384") && contains(family.out, "\"model\":{\"value\":\"/rank0\",\"origin\":\"cli\"}"),
          "family-inspect: " + family.out + family.error);
    const auto serial = e::parse_options(std::vector<std::string>{"--slots", "1", "--no-mtp"});
    const auto serial_config = e::effective_config(serial).dump();
    check(contains(serial_config, "\"http_slots\":{\"value\":1,\"origin\":\"cli\"}") &&
          contains(serial_config, "\"draft\":{\"value\":\"off\",\"origin\":\"cli-opt-out\"}"), "explicit single-slot plan");
    const auto long_context = e::parse_options(std::vector<std::string>{"--ctx", "65536"});
    check(long_context.slots == 1U, "long contexts keep the original per-rank memory bound");
    const auto help = invoke({"serve", "--registry-root", r, "--model", model, "--", "--help"}, host);
    check(help.code == 0 && help.out == e::usage(), "family --help");
    const auto bad = invoke({"serve", "--registry-root", r, "--model", model, "--", "--bogus"}, host);
    check(bad.code == 2 && contains(bad.error, "unknown ernie option: --bogus"), "bad option: " + bad.error);
    const auto badrank = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "2"}, host);
    check(badrank.code == 2 && contains(badrank.error, "--rank must be 0 or 1"), "bad rank: " + badrank.error);
    const auto norank = invoke({"serve", "--registry-root", r, "--model", model, "--", "--model", "/rank0"}, host);
    check(norank.code == 2 && contains(norank.error, "--rank 0|1 is required"), "serve without rank: " + norank.error);
    const auto nodevice = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "0", "--model", "/rank0"}, host);
    check(nodevice.code == 2 && contains(nodevice.error, "device binding"), "serve without device binding: " + nodevice.error);

    // ONE RESOLVER: the native rank's parse and the service's family arguments end with the same Settings and bytes.
    for (const auto& args : std::vector<std::vector<std::string>>{
             {}, {"--rank", "1", "--model", "/m", "--port", "5000", "--ctx", "100", "--max-tokens", "8"},
             {"--max-tokens", "8", "--ctx", "100", "--port", "5000", "--model", "/m", "--rank", "1", "--draft", "off"},
             {"--draft", "auto"}}) {
        const auto o = e::parse_options(args);
        pr::Settings native;
        std::vector<std::string> rest;
        for (std::size_t i = 0; i < args.size(); ++i)
            if (!pr::take_pair_option(args, i, native)) { rest.push_back(args[i]); ++i; }  // --max-tokens N: serve-only
        check(native.rank == o.pair.rank && native.model == o.pair.model && native.port == o.pair.port &&
                  native.context == o.pair.context && native.draft == o.pair.draft &&
                  native.draft_given == o.pair.draft_given, "native rank parser = service parser (Settings)");
        const auto cli = e::effective_config(o).dump() + "\n";
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", model, "--"};
        argv.insert(argv.end(), args.begin(), args.end());
        argv.emplace_back("--print-effective-config");
        const auto served = invoke(argv, host);
        check(served.code == 0 && served.out == cli, "CLI = serve effective config: " + served.out + " vs " + cli);
    }

    // The follower role: the shell runs the loader's follow loop with the parsed options and returns its result.
    e::Options seen;
    unsigned loads = 0;
    sv::ServiceFactories fake;
    e::install_session_service(fake, [&](const e::Options& o, const strix::TokenSamplerOptions&) {
        seen = o;
        ++loads;
        e::SessionAssets assets;
        if (o.pair.rank == 1U) assets.follow = [] { return 7; };
        return assets;
    });
    const auto follower = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "1", "--model", "/rank1", "--port", "5001"}, fake);
    check(follower.code == 7 && loads == 1 && seen.pair.rank == 1U && seen.pair.model == "/rank1" && seen.pair.port == 5001,
          "follower role runs the follow loop: " + std::to_string(follower.code) + follower.error);
    const auto leader = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "0", "--model", "/rank0"}, fake);
    check(leader.code == 2 && contains(leader.error, "incomplete ERNIE serve assets") && seen.pair.rank == 0U,
          "leader without engine refused: " + leader.error);
    check(e::tokenizer_path(seen) == "/rank0/tokenizer.json", "tokenizer defaults to the rank copy");
}

// Host stand-in for pair::PairSlot: the greedy id of a row is a hash of the lane's committed context; windows stage and
// commit like the verify protocol (keep rows, rewind the rest). Counts the windows so the test sees speculation run.
class FakeSlot {
public:
    static std::uint32_t next(std::span<const std::uint32_t> context) {
        std::uint32_t v = 7;
        for (const auto id : context) v = (v * 31U + id) % 11U;  // small vocabulary: lookups find repeats
        return v;
    }
    void allocate_slots(std::uint32_t) {}
    [[nodiscard]] std::uint32_t max_slot_window() const { return pr::kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t) const { return pr::kVerifyRows; }
    [[nodiscard]] bool model_ready() const { return false; }
    std::uint32_t prefill_slot_first(std::uint32_t, std::span<const std::uint32_t> prompt, bool first) {
        if (!first) throw std::logic_error("prompt in one call");
        context.assign(prompt.begin(), prompt.end());
        ++prefills;
        return next(context);
    }
    void stage_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        auto c = context;
        for (std::size_t r = 0; r < ids.size(); ++r) {
            c.push_back(ids[r]);
            top[r] = next(c);
        }
        if (ids.size() > 1U) ++windows;
    }
    void commit_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        context.insert(context.end(), ids.begin(), ids.begin() + keep);
    }
    void decode_slots(std::span<const std::uint32_t>, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        stage_slot_window(0U, ids, top);
        commit_slot_window(0U, ids, 1U);
    }
    void release_slot(std::uint32_t) { context.clear(); }
    void propose(std::uint32_t, std::uint32_t, std::vector<std::uint32_t>& out) { out.clear(); }
    std::vector<std::uint32_t> context;
    unsigned prefills = 0, windows = 0;
};

std::unique_ptr<sv::FixedKvCohort<FakeSlot>> fake_backend(FakeSlot*& slot, const std::string& mode, std::uint32_t context) {
    auto owned = std::make_unique<FakeSlot>();
    slot = owned.get();
    auto backend = std::make_unique<sv::FixedKvCohort<FakeSlot>>(std::move(owned), context, pr::kVerifyRows, 1U);
    backend->bind_lanes(std::make_unique<pr::PairDraft<FakeSlot>>(*slot, mode));
    return backend;
}

// The command line path: pair::generate's decoder over the same backend shape and the same resolver.
std::vector<std::uint32_t> cli_ids(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, const std::string& mode,
                                   std::uint32_t context) {
    FakeSlot* slot = nullptr;
    auto backend = fake_backend(slot, mode, context);
    sv::CohortDecoder decoder(*backend, pr::cohort_config(context, mode));
    sv::CohortRequest run;
    run.prompt = prompt;
    run.max_tokens = max_tokens;
    run.context_tokens = context - static_cast<std::uint32_t>(prompt.size());
    run.reuse = run.retain = false;
    decoder.submit(std::move(run));
    decoder.run();
    auto results = decoder.take_finished();
    check(results.size() == 1U && results[0].error.empty(), "cli path finished");
    return results.empty() ? std::vector<std::uint32_t>{} : results[0].ids;
}

std::vector<std::uint32_t> served_ids(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, const std::string& mode,
                                      std::uint32_t context, unsigned& windows) {
    FakeSlot* slot = nullptr;
    e::LeaderAssets assets;
    assets.backend = fake_backend(slot, mode, context);
    assets.config = pr::cohort_config(context, mode);
    e::CohortOwner owner(assets);
    std::vector<std::vector<std::uint32_t>> all;
    for (int request = 0; request < 2; ++request) {  // two requests on the resident lane: the second equals the first
        sv::GenerationJob job;
        job.prompt = prompt;
        job.max_tokens = max_tokens;
        auto ticket = owner.queue().submit(job);
        check(bool(ticket), "queue admits the request");
        if (!ticket) return {};
        for (unsigned step = 0; step < 10000U; ++step) {
            const auto q = owner.queue().snapshot();
            if (q.running == 0 && q.queued == 0) break;
            owner.session().runtime().step(false);
        }
        bool done = false;
        auto ids = ticket->wait(std::chrono::milliseconds(0), done, false);
        check(done && ticket->error().empty(), "served request finished: " + ticket->error());
        all.push_back(std::move(ids));
    }
    check(all.size() == 2U && all[0] == all[1], "resident lane: a second request repeats the first");
    windows = slot->windows;
    return all.empty() ? std::vector<std::uint32_t>{} : all[0];
}

void parity_tests() {
    const std::vector<std::uint32_t> prompt{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4};
    for (const std::string mode : {"off", "lookup", "auto"}) {
        unsigned windows = 0;
        const auto cli = cli_ids(prompt, 48U, mode, 4096U);
        const auto served = served_ids(prompt, 48U, mode, 4096U, windows);
        check(cli.size() == 48U && served == cli, "served ids equal the command line ids, draft " + mode);
        if (mode == "off") check(windows == 0U, "draft off: no verify windows");
    }
}
}  // namespace

int main() {
    try {
        const auto root = std::filesystem::temp_directory_path() / "strix-ernie-serve-tests";
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
        shell_tests(root);
        parity_tests();
        std::filesystem::remove_all(root, ignored);
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: exception " << ex.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_serve_tests PASS\n";
    return 0;
}

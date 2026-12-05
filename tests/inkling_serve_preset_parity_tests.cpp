// CLI values = server values for STRIX_SERVE_PRESET: the command line (apps/inkling2_mini_cli.hpp) and the server
// (src/inkling2/inkling2_mini_serve.cpp) both bind the set through bind_mini_serve_preset and page K/V through
// mini_preset_kv_paged (the set's K/V default follows the resolved paging), then bind the process K/V writer. This test drives both call sequences over the env combinations
// (set on/off, explicit member overrides, --kv given/absent, STRIX_INK_KV_PAGED explicit, profile exact/fast/turbo,
// CUDA/HIP) and checks identical members, K/V request, paged flag, K/V resolution and refusal; and that both sources
// call the shared binder (no private copy of the set binding).
#include "inkling2/inkling2_mini_serve_preset.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/profile/drafter.hpp"

#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>

using namespace strix;
using namespace strix::inkling2;
namespace kvp = session::kv_precision;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL " << what << '\n';
    }
}

struct Outcome {
    bool refused = false;
    bool baseline = false;
    std::map<std::string, std::string> members;
    std::optional<kvp::Precision> kv_value;
    bool kv_native = false;
    std::string kv_spelling;
    bool paged = false;
    std::string kv_word;
    std::string receipt;
    unsigned writer = 0U;
    std::string drafter;  // shared drafter lever draft.split-kv-window through the bound lookup
    bool operator==(const Outcome&) const = default;
};

using Env = std::map<std::string, std::string>;

profile::Lookup lookup_of(const Env& env) {
    return [&env](const char* key) -> const char* {
        const auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}

Outcome finish(bool on, const profile::Lookup& bound, const kvp::Request& request, std::string_view backend,
               profile::Name tier, std::ostringstream& receipt) {
    Outcome o;
    o.baseline = on;
    for (const auto& m : kMiniServePresetMembers)
        if (const char* v = profile::environment(bound, m.env)) o.members[std::string(m.env)] = v;
    // The drafter reads its lever through the same bound lookup (dflash Resident's env argument).
    try {
        o.drafter = profile::drafter::split_kv_window(tier, backend == "hip", bound) ? "1" : "0";
    } catch (const std::invalid_argument& e) {
        o.drafter = std::string("refused: ") + e.what();
    }
    for (const auto& m : kMiniServePresetCudaMembers)
        if (const char* v = profile::environment(bound, m.env)) o.members[std::string(m.env)] = v;
    kvp::Request kv = request;
    o.paged = mini_preset_kv_paged(on, backend, tier, 0U, kv, false);
    o.kv_value = kv.value;
    o.kv_native = kv.native;
    o.kv_spelling = kv.spelling;
    try {
        const auto res = resolve_mini_kv(tier, kv, backend, o.paged);
        o.kv_word = std::string(kvp::word(res.precision)) + "@" + res.form;
        o.writer = static_cast<unsigned>(serve::resident_kv_writer(res));
    } catch (const std::exception& e) {
        o.kv_word = std::string("error: ") + e.what();
    }
    o.receipt = receipt.str();
    return o;
}

// The server sequence (inkling2_mini_serve.cpp): requested tier from --profile, bind, then K/V.
Outcome server(const Env& env, std::optional<std::string> kv, std::string_view backend, profile::Name tier) {
    profile::Lookup lookup = lookup_of(env);
    kvp::Request request;
    if (kv) kvp::set(request, *kv);
    std::ostringstream receipt;
    try {
        const bool on = bind_mini_serve_preset(tier, backend, lookup, &receipt);
        return finish(on, lookup, request, backend, tier, receipt);
    } catch (const std::invalid_argument&) {
        Outcome o;
        o.refused = true;
        return o;
    }
}

// The command-line sequence (apps/inkling2_mini_cli.hpp): optional --profile (unset = default), bind, then K/V.
Outcome cli(const Env& env, std::optional<std::string> kv, std::string_view backend, std::optional<profile::Name> tier) {
    profile::Lookup lookup = lookup_of(env);
    kvp::Request request;
    if (kv) kvp::set(request, *kv);
    std::ostringstream receipt;
    const auto requested = tier.value_or(profile::Name::standard);
    try {
        const bool on = bind_mini_serve_preset(requested, backend, lookup, &receipt);
        return finish(on, lookup, request, backend, requested, receipt);
    } catch (const std::invalid_argument&) {
        Outcome o;
        o.refused = true;
        return o;
    }
}

// Both STRIX_SERVE_PRESET stages of the one dispatcher, in the order the command line and the server call them: the
// option stage (turbo-wide binds, unknown refused) with the explicit --profile, the model default when none was given
// or bound, then the tier stage (wide binds). Process exports are discarded (the test lookup carries every value).
struct Dispatch {
    bool refused = false;
    std::string error;
    std::optional<profile::Name> tier;
    bool wide = false;
    std::string receipt;
    bool operator==(const Dispatch&) const = default;
};
Dispatch dispatch(const Env& env, std::string_view backend, std::optional<profile::Name> tier) {
    Dispatch d;
    profile::Lookup lookup = lookup_of(env);
    std::ostringstream receipt;
    try {
        (void)bind_mini_serve_preset_options(backend, tier, false, false, &receipt, lookup,
                                             [](const char*, const char*) { return true; });
        if (!tier) tier = profile::parse(model_data::inkling2_mini::presets::default_);
        d.wide = bind_mini_serve_preset(*tier, backend, lookup, &receipt);
        d.tier = tier;
    } catch (const std::invalid_argument& e) {
        d.refused = true;
        d.error = e.what();
    }
    d.receipt = receipt.str();
    return d;
}

std::string source(const char* rel) {
    std::ifstream in(std::string(STRIX_SOURCE_DIR) + "/" + rel);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

}  // namespace

int main() {
    // One dispatcher: {wide, turbo-wide, junk} x {command line, server} x {cuda, hip}. Neither sub-binder refuses the
    // other's value; an unknown value is refused once (by the dispatcher); CLI = server for every cell.
    for (const char* value : {"wide", "turbo-wide", "junk"})
        for (const char* backend : {"cuda", "hip"})
            for (const auto tier : std::array<std::optional<profile::Name>, 3>{std::nullopt, profile::Name::fast,
                                                                               profile::Name::turbo}) {
                const Env env{{"STRIX_SERVE_PRESET", value}};
                const auto c = dispatch(env, backend, tier), s = dispatch(env, backend, tier);
                const std::string cell = std::string(value) + "/" + backend + "/" +
                                         (tier ? profile::name(*tier) : std::string("default"));
                check(c == s, "dispatcher CLI = server " + cell);
                const std::string_view v(value), b(backend);
                if (v == "junk") {
                    check(c.refused && c.error.find("is not a preset") != std::string::npos, "unknown refused " + cell);
                } else if (v == "turbo-wide") {
                    const bool ok = b == "hip" && (!tier || *tier == profile::Name::turbo);
                    check(c.refused != ok, "turbo-wide admission " + cell);
                    check(c.error.find("expects wide") == std::string::npos, "wide binder ignores turbo-wide " + cell);
                    if (ok)
                        check(c.tier == profile::Name::turbo && !c.wide &&
                                  c.receipt.find("strix-serve-preset/v1 preset=turbo-wide") != std::string::npos &&
                                  c.receipt.find("[serve-preset") == std::string::npos,
                              "turbo-wide binds only its table " + cell);
                } else {
                    check(c.error.find("is not a preset") == std::string::npos, "turbo-wide table ignores wide " + cell);
                    if (tier) {
                        check(!c.refused && c.wide && c.receipt.find("strix-serve-preset/v1") == std::string::npos,
                              "wide binds only its set " + cell);
                        check((c.receipt.find("[serve-preset-cuda]") != std::string::npos) == (b == "cuda"),
                              "wide CUDA members only on cuda " + cell);
                    }
                }
            }
    const Env base_off{};
    const Env base_on{{"STRIX_SERVE_PRESET", "wide"}};
    // TURBO adds the W6 register-B member; FAST does not; an explicit value wins.
    for (const auto tier : {profile::Name::fast, profile::Name::turbo}) {
        Env explicit_off = base_on;
        explicit_off["STRIX_INK_W6_REGISTER_B"] = "0";
        for (const Env* env : std::array<const Env*, 2>{&base_on, &explicit_off}) {
            profile::Lookup lookup = lookup_of(*env);
            std::ostringstream receipt;
            static_cast<void>(bind_mini_serve_preset(tier, "cuda", lookup, &receipt));
            const char* v = profile::environment(lookup, "STRIX_INK_W6_REGISTER_B");
            const bool want_on = tier == profile::Name::turbo && env == &base_on;
            check(want_on ? (v && std::string_view(v) == "1") : (!v || std::string_view(v) != "1"),
                  "preset W6 register-B member follows the tier");
        }
    }
    Env base_override = base_on;
    base_override["STRIX_INK_TENSOR_HEAD"] = "0";
    base_override["STRIX_INK_TENSOR_DRAFT"] = "0";
    const Env envs[] = {base_off, base_on, base_override, Env{{"STRIX_SERVE_PRESET", "0"}}};
    const std::optional<std::string> kvs[] = {std::nullopt, std::string("bf16"), std::string("nvfp4"),
                                              std::string("nvfp4-recip"), std::string("nvfp4-mae-v1"),
                                              std::string("fp8-e4m3")};
    const profile::Name tiers[] = {profile::Name::standard, profile::Name::fast, profile::Name::turbo};
    const char* paged_env[] = {nullptr, "0", "1"};
    const std::string_view backends[] = {"cuda", "hip"};
    unsigned cases = 0;
    for (const char* pe : paged_env) {
        if (pe) setenv("STRIX_INK_KV_PAGED", pe, 1);
        else unsetenv("STRIX_INK_KV_PAGED");
        for (const auto& env : envs)
            for (const auto& kv : kvs)
                for (const auto tier : tiers)
                    for (const auto backend : backends) {
                        const auto s = server(env, kv, backend, tier);
                        const auto c = cli(env, kv, backend, tier);
                        ++cases;
                        const std::string tag = std::string(backend) + " tier=" +
                                                std::to_string(static_cast<unsigned>(tier)) + " kv=" +
                                                kv.value_or("-") + " paged=" + (pe ? pe : "-") +
                                                " set=" + (env.count("STRIX_SERVE_PRESET") ? env.at("STRIX_SERVE_PRESET") : "-");
                        check(s == c, "cli != server " + tag);
                        const bool on = env.count("STRIX_SERVE_PRESET") && env.at("STRIX_SERVE_PRESET") == "wide";
                        if (on && tier == profile::Name::standard) check(s.refused, "EXACT must refuse " + tag);
                        if (!on) {
                            check(!s.refused && !s.baseline && s.receipt.empty(), "off binds nothing " + tag);
                            check(s.members.size() == static_cast<std::size_t>(env.count("STRIX_INK_TENSOR_HEAD")),
                                  "off members " + tag);
                        }
                        if (on && tier != profile::Name::standard) {
                            check(s.baseline && !s.refused, "on " + tag);
                            check(s.members.at("STRIX_INK_TENSOR_ATTENTION") == "1", "member bound " + tag);
                            check(s.members.at("STRIX_INK_TENSOR_HEAD") == (env.count("STRIX_INK_TENSOR_HEAD") ? "0" : "1"),
                                  "explicit member wins " + tag);
                            const bool paged = pe ? std::string(pe) == "1" : true;
                            check(s.paged == paged, "paged " + tag);
                            // Explicit --kv wins; otherwise NVFP4 only when K/V is paged (STRIX_INK_KV_PAGED=0 keeps
                            // the backend default).
                            check(kv ? s.kv_spelling == "--kv"
                                     : paged ? (s.kv_value == kvp::Precision::nvfp4 && s.kv_spelling == "STRIX_SERVE_PRESET" &&
                                                (backend == "hip" || s.kv_word == "nvfp4@kv-nvfp4-g16-paged16-mae-v2"))
                                             : !s.kv_value.has_value(),
                                  "kv request " + tag);
                            check(s.receipt.find("[serve-preset] wide members:") == 0, "receipt " + tag);
                            check(s.receipt.find("STRIX_SERVE_FIXED_DEPTH=1(bound)") != std::string::npos &&
                                      s.receipt.find("STRIX_SERVE_WIDE_MIXED_GRAPHS=1(bound)") != std::string::npos,
                                  "serve switches bound " + tag);
                            check(s.receipt.find("(absent)") == std::string::npos, "every member present " + tag);
                            const bool cuda_set = s.receipt.find("[serve-preset-cuda] wide members:") != std::string::npos;
                            check(backend == "cuda" ? cuda_set &&
                                          s.receipt.find("STRIX_INK_MOE_BLOCK_SCALED_DECODE=1(bound)") != std::string::npos &&
                                          s.receipt.find("STRIX_MOE_EXPERT_GEMM=w4a4(bound)") != std::string::npos
                                                    : !cuda_set,
                                  "CUDA tensor-core MoE members " + tag);
                        }
                    }
    }
    // The preset binds the drafter's split-KV window attention on HIP TURBO only (CUDA never; FAST never); an explicit
    // member value wins; CLI == server through the bound lookup.
    for (const auto backend : backends)
        for (const auto tier : {profile::Name::fast, profile::Name::turbo})
            for (const char* member : {static_cast<const char*>(nullptr), "0"}) {
                Env env = base_on;
                if (member) env[std::string(profile::drafter::kSplitKvWindowEnv)] = member;
                const auto s = server(env, std::nullopt, backend, tier);
                const auto c = cli(env, std::nullopt, backend, tier);
                const std::string tag = std::string(backend) + " tier=" + profile::name(tier) +
                                        " member=" + (member ? member : "-");
                check(s.drafter == c.drafter, "drafter cli != server " + tag);
                const bool want = backend == "hip" && tier == profile::Name::turbo && !member;
                check(s.drafter == (want ? "1" : "0"), "preset binds the drafter split-KV window " + tag + ": " + s.drafter);
            }
    // An unset CLI --profile is the default (EXACT) column: the set refuses the same way the server's exact does.
    check(cli(base_on, std::nullopt, "cuda", std::nullopt).refused, "cli unset profile refuses");
    // Both entry points call the shared binder; neither binds the set privately.
    for (const char* rel : {"apps/inkling2_mini_cli.hpp", "src/inkling2/inkling2_mini_serve.cpp"}) {
        const auto text = source(rel);
        check(!text.empty(), std::string("read ") + rel);
        check(text.find("bind_mini_serve_preset(") != std::string::npos, std::string("shared binder in ") + rel);
        check(text.find("switch_set::bind(") == std::string::npos, std::string("no private set binding in ") + rel);
        check(text.find("mini_preset_kv_paged(serve_preset") != std::string::npos, std::string("paged default in ") + rel);
        check(text.find("bind_mini_kv_writer(") != std::string::npos, std::string("kv writer in ") + rel);
        // Same order on both paths: decode-step settings, then the preset, then the profile resolution.
        const auto step = text.find("kMiniDecodeStepSettings"), preset = text.find("bind_mini_serve_preset("),
                   profile_at = text.find("resolve_mini_profile(");
        check(step != std::string::npos && step < preset && preset < profile_at, std::string("bind order in ") + rel);
    }
    unsetenv("STRIX_INK_KV_PAGED");
    // A value other than the preset's is refused on both paths; "0" is off.
    check(server(Env{{"STRIX_SERVE_PRESET", "1"}}, std::nullopt, "cuda", profile::Name::fast).refused, "value 1 refused");
    // The serve-core members reach the process environment the serve core reads (both paths call the one binder).
    check(envcfg::lookup_unrecorded("STRIX_SERVE_FIXED_DEPTH") != nullptr &&
              std::string_view(envcfg::lookup_unrecorded("STRIX_SERVE_FIXED_DEPTH")) == "1" &&
              envcfg::lookup_unrecorded("STRIX_SERVE_WIDE_MIXED_GRAPHS") != nullptr &&
              std::string_view(envcfg::lookup_unrecorded("STRIX_SERVE_WIDE_MIXED_GRAPHS")) == "1" &&
              envcfg::lookup_unrecorded("STRIX_MOE_EXPERT_GEMM") != nullptr &&
              std::string_view(envcfg::lookup_unrecorded("STRIX_MOE_EXPERT_GEMM")) == "w4a4",
          "serve switches exported");
    std::cout << "inkling serve preset parity: " << cases << " cases, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}

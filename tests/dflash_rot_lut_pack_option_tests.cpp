// --dflash-rot-lut PACK | off (strix/spec/dflash/rot_lut_pack_option.hpp): the option's value, the named pack's
// requirements and the discovery of a *.rotlut-pack inside or beside the block drafter's directory. Host only: every
// entry point (command line and server, any engine) resolves its choice through these functions.
#include "strix/spec/dflash/rot_lut_pack_option.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

namespace rl = strix::dflash_rot_lut;
namespace fs = std::filesystem;
using strix::profile::Name;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

template <class Fn>
std::string refusal(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

void touch(const fs::path& path) { std::ofstream(path, std::ios::binary) << "x"; }

void option_value() {
    rl::PackRequest named;
    rl::take_pack_option(named, "packs/drafter.rotlut-pack");
    expect(named.named() && !named.off && named.path == "packs/drafter.rotlut-pack", "a path names the pack");
    rl::PackRequest off;
    rl::take_pack_option(off, "off");
    expect(off.off && !off.named(), "off keeps the drafter's stored matrices");
    expect(refusal([&] { rl::take_pack_option(named, "other.rotlut-pack"); }) == "duplicate --dflash-rot-lut" &&
               refusal([&] { rl::take_pack_option(off, "x.rotlut-pack"); }) == "duplicate --dflash-rot-lut",
           "a repeat is refused");
    rl::PackRequest fresh;
    expect(!refusal([&] { rl::take_pack_option(fresh, ""); }).empty() &&
               !refusal([&] { rl::take_pack_option(fresh, "--generate"); }).empty() && !fresh.named() && !fresh.off,
           "a missing value is refused and leaves the request unset");
    expect(rl::pack_source_name(rl::PackSource::off) == "off" && rl::pack_source_name(rl::PackSource::named) == "named" &&
               rl::pack_source_name(rl::PackSource::discovered) == "discovered", "source names");
}

void resolution(const fs::path& root) {
    const fs::path model = root / "model";
    const fs::path drafter = model / "dflash2";
    fs::create_directories(drafter);
    const fs::path embedded = model / "checkpoint.safetensors";
    touch(embedded);

    // Named.
    rl::PackRequest named;
    named.path = "any/where.rotlut-pack";
    for (const Name tier : {Name::standard, Name::fast, Name::turbo, Name::quality}) {
        const auto choice = rl::resolve_pack(named, drafter, tier);
        expect(choice.source == rl::PackSource::named && choice.candidates.size() == 1U &&
                   choice.candidates.front() == named.path, "a named pack is the one candidate on every tier");
    }
    expect(refusal([&] { (void)rl::resolve_pack(named, {}, Name::fast); }).find("requires a bound block drafter") !=
               std::string::npos, "a named pack without a block drafter is refused by name");
    expect(refusal([&] { (void)rl::resolve_pack(named, embedded, Name::fast); }).find("requires a drafter directory") !=
               std::string::npos, "a named pack for an embedded drafter is refused by name");

    // Nothing to discover.
    const rl::PackRequest unset;
    expect(!rl::resolve_pack(unset, drafter, Name::fast).enabled(), "no pack: nothing binds");
    touch(model / "notes.txt");
    touch(drafter / "model.safetensors");
    fs::create_directories(model / "directory.rotlut-pack");
    expect(!rl::resolve_pack(unset, drafter, Name::turbo).enabled(), "other files and directories are not packs");

    // Beside the drafter directory.
    touch(model / "b-lut6.rotlut-pack");
    touch(model / "a-lut4.rotlut-pack");
    {
        const auto choice = rl::resolve_pack(unset, drafter, Name::fast);
        expect(choice.source == rl::PackSource::discovered && choice.candidates.size() == 2U &&
                   fs::path(choice.candidates[0]).filename() == "a-lut4.rotlut-pack" &&
                   fs::path(choice.candidates[1]).filename() == "b-lut6.rotlut-pack",
               "packs beside the drafter directory are discovered in name order");
        const auto trailing = rl::resolve_pack(unset, fs::path(drafter.string() + "/"), Name::turbo);
        expect(trailing.source == rl::PackSource::discovered && trailing.candidates == choice.candidates,
               "a trailing separator names the same directory");
    }
    for (const Name tier : {Name::standard, Name::quality})
        expect(!rl::resolve_pack(unset, drafter, tier).enabled(), "EXACT and the other tiers never discover");
    rl::PackRequest off;
    off.off = true;
    expect(!rl::resolve_pack(off, drafter, Name::fast).enabled(), "off wins over a discoverable pack");
    expect(!rl::resolve_pack(unset, embedded, Name::fast).enabled() && !rl::resolve_pack(unset, {}, Name::fast).enabled(),
           "an embedded drafter and no drafter discover nothing");

    // Inside the drafter directory: it wins over the ones beside it.
    touch(drafter / "inside.rotlut-pack");
    {
        const auto choice = rl::resolve_pack(unset, drafter, Name::fast);
        expect(choice.source == rl::PackSource::discovered && choice.candidates.size() == 1U &&
                   fs::path(choice.candidates.front()).filename() == "inside.rotlut-pack",
               "a pack inside the drafter directory wins over the ones beside it");
    }
    expect(rl::packs_in(root / "missing").empty() && rl::packs_in(embedded).empty(), "an unreadable directory holds no pack");
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("strix-dflash-rot-lut-pack-option-" + std::to_string(std::random_device{}()));
    fs::create_directories(root);
    try {
        option_value();
        resolution(root);
    } catch (const std::exception& e) {
        ++failures;
        std::fprintf(stderr, "FAIL unexpected exception: %s\n", e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures == 0) {
        std::puts("dflash rot-lut pack option: PASS");
        return 0;
    }
    std::fprintf(stderr, "dflash rot-lut pack option: %d failure(s)\n", failures);
    return 1;
}

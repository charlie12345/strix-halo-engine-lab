#pragma once
// --dflash-rot-lut PACK | off: which rot-lut pack of the block drafter's projection matrices an entry point binds
// (strix/spec/dflash/rot_lut_projector.hpp holds the device half). Host only, any engine and backend, so the command
// line, the server and the host tests resolve the same choice.
//
//   --dflash-rot-lut PACK   the named pack. It is admitted against the drafter's own checkpoint digest and config; a
//                           pack that does not admit is refused by name (never a silent BF16 run).
//   --dflash-rot-lut off    the drafter's BF16 matrices, whatever sits beside the drafter.
//   (no option)             discovery, FAST / TURBO only: the *.rotlut-pack files inside the drafter directory, or,
//                           when it holds none, the ones beside it, in name order. The first one coded from the
//                           drafter's checkpoint binds; a pack coded from other bytes (the target's own pack beside the
//                           model, a stale drafter pack) is skipped, and when candidates exist and none admits the
//                           drafter keeps its BF16 matrices under one strix-decline/v1 record. EXACT and the other
//                           tiers never discover: without the option they run the stored matrices.
//
// The drafter only proposes: the target verifies every emitted id, so the pack never decides a target id. Its
// evaluations are their own numerical identities (the projector's record line names them).
// Home: shared (strix::dflash_rot_lut).
#include "strix/engine_profile.hpp"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace strix::dflash_rot_lut {

inline constexpr std::string_view kPackOption = "--dflash-rot-lut";
inline constexpr std::string_view kPackExtension = ".rotlut-pack";

// What the entry point was given. Neither a path nor off: discovery.
struct PackRequest {
    std::string path;
    bool off = false;
    [[nodiscard]] bool named() const noexcept { return !path.empty(); }
};

// The value of one --dflash-rot-lut occurrence. Throws std::invalid_argument for a missing value or a repeat.
inline void take_pack_option(PackRequest& request, std::string_view value) {
    if (request.named() || request.off) throw std::invalid_argument("duplicate " + std::string(kPackOption));
    if (value.empty() || value.starts_with("--"))
        throw std::invalid_argument(std::string(kPackOption) + " requires a pack path or off");
    if (value == "off") request.off = true;
    else request.path = std::string(value);
}

enum class PackSource { off, named, discovered };
[[nodiscard]] constexpr std::string_view pack_source_name(PackSource source) noexcept {
    switch (source) {
    case PackSource::off: return "off";
    case PackSource::named: return "named";
    case PackSource::discovered: return "discovered";
    }
    return "off";
}

struct PackChoice {
    PackSource source = PackSource::off;
    std::vector<std::string> candidates;  // named: one; discovered: every candidate, in the order they are tried
    [[nodiscard]] bool enabled() const noexcept { return !candidates.empty(); }
};

// The *.rotlut-pack regular files of `directory`, by name. Empty for a path that is not a readable directory.
[[nodiscard]] inline std::vector<std::string> packs_in(const std::filesystem::path& directory) {
    std::vector<std::string> out;
    std::error_code error;
    for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
        std::error_code entry_error;
        if (it->is_regular_file(entry_error) && !entry_error && it->path().extension() == kPackExtension)
            out.push_back(it->path().string());
    }
    std::ranges::sort(out);
    return out;
}

// `drafter`: the bound block drafter's path (empty: no block drafter). A named pack needs a drafter directory
// (config.json + model.safetensors: the checkpoint the pack was coded from); anything else is refused by name.
[[nodiscard]] inline PackChoice resolve_pack(const PackRequest& request, const std::filesystem::path& drafter,
                                             profile::Name tier) {
    std::error_code error;
    const bool directory = !drafter.empty() && std::filesystem::is_directory(drafter, error) && !error;
    if (request.named()) {
        if (drafter.empty())
            throw std::invalid_argument(std::string(kPackOption) + ": requires a bound block drafter (--dflash DIR)");
        if (!directory)
            throw std::invalid_argument(std::string(kPackOption) + ": requires a drafter directory (config.json and "
                                        "model.safetensors), not a checkpoint with an embedded drafter");
        return {PackSource::named, {request.path}};
    }
    if (request.off || !directory || (tier != profile::Name::fast && tier != profile::Name::turbo)) return {};
    auto found = packs_in(drafter);
    if (found.empty()) {
        // "Beside" the directory: its parent. A relative single-component path has the current directory as parent.
        auto parent = std::filesystem::absolute(drafter, error).lexically_normal();
        if (!error) {
            if (!parent.has_filename()) parent = parent.parent_path();  // a trailing separator
            found = packs_in(parent.parent_path());
        }
    }
    if (found.empty()) return {};
    return {PackSource::discovered, std::move(found)};
}

}  // namespace strix::dflash_rot_lut

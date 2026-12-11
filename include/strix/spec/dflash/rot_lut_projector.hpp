#pragma once
// --dflash-rot-lut PACK | off, opened: the rot-lut projector of a block drafter (strix/hip_rot_lut_dflash_projector.hpp,
// the device half) from the choice an entry point resolved (strix/spec/dflash/rot_lut_pack_option.hpp: the named pack,
// or the packs discovered beside the drafter). A named pack that does not admit is refused, a discovered candidate
// that does not admit is skipped, and a discovery that binds nothing is one strix-decline/v1 record. Without a choice
// nothing here is built and the drafter runs its BF16 weights.
//
// Every engine's command line and server reach the projector through open() (the resident decoder's binder is
// spec/lane/resident_draft_binding.hpp). HIP only. Home: shared (strix::dflash_rot_lut).
#include "strix/hip_rot_lut_dflash_projector.hpp"
#include "strix/profile/decline.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/rot_lut_pack_option.hpp"

#include <filesystem>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>

namespace strix::dflash_rot_lut {

// The projector of a resolved choice for the drafter directory `drafter` (config.json + model.safetensors), or null
// when the choice is off. A named pack is admitted or refused (std::invalid_argument / std::runtime_error, as the
// constructor). Discovered candidates are tried in order: the first that admits binds, the others are skipped with one
// line each, and when none admits the drafter keeps its BF16 matrices under one strix-decline/v1 record.
[[nodiscard]] inline std::unique_ptr<Projector> open(const PackChoice& choice, const std::filesystem::path& drafter,
                                                     std::ostream& log) {
    if (!choice.enabled()) return {};
    const auto config = spec::dflash::open_asset(drafter).config;
    const auto checkpoint = drafter / "model.safetensors";
    if (choice.source == PackSource::named) {
        auto projector = std::make_unique<Projector>(choice.candidates.front(), checkpoint, config);
        log << "strix-dflash-rot-lut-pack/v1 source=named pack=" << choice.candidates.front() << " identity="
            << projector->identity() << '\n';
        return projector;
    }
    std::string last;
    try {
        const auto digest = Projector::checkpoint_digest(checkpoint);
        for (const auto& candidate : choice.candidates) {
            try {
                auto projector = std::make_unique<Projector>(candidate, digest, config);
                log << "strix-dflash-rot-lut-pack/v1 source=discovered pack=" << candidate << " identity="
                    << projector->identity() << " off_switch=\"" << kPackOption << " off\"\n";
                return projector;
            } catch (const std::invalid_argument& error) {
                last = error.what();
                log << "strix-dflash-rot-lut-pack/v1 source=discovered pack=" << candidate << " skipped: " << last
                    << '\n';
            }
        }
    } catch (const std::invalid_argument& error) {
        last = error.what();
    }
    (void)profile::record_decline({std::string(kPackOption), "discovered", "bf16", profile::DeclineOrigin::load, {},
        "no pack beside the block drafter was coded from its checkpoint for this device (" +
            std::to_string(choice.candidates.size()) + " candidate(s); last: " + last + ")"}, log);
    return {};
}

}  // namespace strix::dflash_rot_lut

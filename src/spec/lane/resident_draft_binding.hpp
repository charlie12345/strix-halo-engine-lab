#pragma once
// What an entry point lends the block drafters of a resident decoder (serve/resident_decoder.hpp bind_draft), resolved
// once at load and read by every drafter built on that decoder through spec::ResidentDFlashTarget, so the command
// line and each served lane binding get the same bindings:
//
//   --dflash-rot-lut PACK | off   rot-lut images of the drafter's projection matrices
//                                 (strix/spec/dflash/rot_lut_pack_option.hpp: named, off, or the pack discovered
//                                 beside the drafter under FAST / TURBO). HIP; another backend refuses a named pack
//                                 by name and discovers nothing.
//   shortlist head policy         the model's [drafter.policy.block_shortlist] rows (STRIX_DFLASH_SHORTLIST_HEAD).
//
// Call it after the decoder is built and before a drafter is: a drafter reads the bindings at construction.
// Nothing of one model lives here. Home: shared (resident lane bindings).
#include "strix/engine_profile.hpp"
#include "strix/spec/dflash/rot_lut_pack_option.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"

#if defined(__HIPCC__)
#include "strix/spec/dflash/rot_lut_projector.hpp"
#endif

#include <filesystem>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::spec {

struct ResidentDraftRequest {
    dflash_rot_lut::PackRequest rot_lut;
    std::filesystem::path block_drafter;  // the bound block drafter's path; empty: none
    profile::Name tier = profile::Name::standard;
    dflash::shortlist::Geometry shortlist{};        // vocab is the decoder's (set by the target adapter)
    dflash::shortlist::PressureConfig pressure{};
    bool shortlist_default = false;
};

template <class Decoder>
void bind_resident_draft(Decoder& decoder, const ResidentDraftRequest& request, [[maybe_unused]] std::ostream& log) {
    typename Decoder::DraftBindings bound;
    bound.shortlist = request.shortlist;
    bound.pressure = request.pressure;
    bound.shortlist_default = request.shortlist_default;
#if defined(__HIPCC__)
    bound.projector = dflash_rot_lut::open(
        dflash_rot_lut::resolve_pack(request.rot_lut, request.block_drafter, request.tier), request.block_drafter, log);
#else
    if (request.rot_lut.named())
        throw std::invalid_argument(std::string(dflash_rot_lut::kPackOption) +
                                    ": the rot-lut images of the block drafter are bound on the HIP drafter only");
#endif
    decoder.bind_draft(std::move(bound));
}

}  // namespace strix::spec

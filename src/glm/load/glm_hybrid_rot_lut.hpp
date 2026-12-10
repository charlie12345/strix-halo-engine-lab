#pragma once
// GLM-5.3 binding of the hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): the tensor naming map and
// the roles this family's engine has a launch site for. The routed expert banks (layers.N.mlp.experts.E) stay on
// their EXL3 trellis storage; the overlay contract refuses a pack that codes one.
//
// Launch site today: the vocabulary head (lm_head), each rank's vocabulary slice as a row window, for the target
// passes and for the MTP draft head pass (a `drafter`-labelled head serves the draft pass only). The dense and
// shared-expert roles, and the matrices of the MTP layer, are admitted by the contract and stay on their incumbent
// storage until their sites bind the shared launch.
#include "strix/weight/hybrid_rot_lut_overlay.hpp"

namespace strix::glm::hybrid_rot_lut {

namespace hy = weight::hybrid_rot_lut;


inline constexpr std::string_view kMtpLayer = ".layers.45.";  // the MTP drafter layer (glm_model_facts.hpp)

// Module names; a non-routed matrix of the MTP layer is a drafter matrix.
[[nodiscard]] inline hy::Site classify(std::string_view tensor) noexcept {
    hy::Site site = hy::classify_module_names(tensor);
    if (tensor.find(kMtpLayer) != std::string_view::npos && (site.role == hy::Role::dense || site.role == hy::Role::shared_expert))
        site.role = hy::Role::drafter;
    return site;
}

inline constexpr hy::Family kFamily{"glm", "EXL3 trellis routed banks", classify,
                                    hy::mask(hy::Role::head) | hy::mask(hy::Role::drafter), 0};

}  // namespace strix::glm::hybrid_rot_lut

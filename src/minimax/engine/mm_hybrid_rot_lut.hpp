#pragma once
// MiniMax-M3.1 binding of the hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): the tensor naming map
// and the roles this family's engine has a launch site for. The routed expert banks (layers.N.*.experts.E) stay on
// their EXL3 trellis storage; the overlay contract refuses a pack that codes one.
//
// Launch site today: the vocabulary head (language_model.lm_head), each rank's vocabulary slice as a row window, for
// the target's head tiles and the drafter's block-major logits (a `drafter`-labelled head serves the draft pass
// only). The dense and shared-expert roles are admitted by the contract and stay on their incumbent storage until
// their sites bind the shared launch.
#include "strix/weight/hybrid_rot_lut_overlay.hpp"

namespace strix::minimax::hybrid_rot_lut {

namespace hy = weight::hybrid_rot_lut;


inline constexpr hy::Family kFamily{"minimax", "EXL3 trellis routed banks", hy::classify_module_names,
                                    hy::mask(hy::Role::head) | hy::mask(hy::Role::drafter), 0};

}  // namespace strix::minimax::hybrid_rot_lut

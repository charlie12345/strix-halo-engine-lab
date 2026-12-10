#pragma once
// DeepSeek-V4.1 binding of the hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): the tensor naming map
// and the roles this family's forwards (the rank command line's device forward and the server's batch forward) have a
// launch site for. The routed expert banks (blk.N.ffn_*_exps) stay on the storage the family loads them in; the
// overlay contract refuses a pack that codes one.
//
// Launch site today: the vocabulary head (output.weight), each rank's vocabulary slice as a row window, placed by
// strix/ds41_head_rows.hpp in both forwards. The dense and shared-expert roles are admitted by the contract and stay
// on their incumbent storage until their sites bind the shared launch (the pair cuts o_b by input columns, which a
// row window does not express). The DSpark drafter is a checkpoint of its own: a pack bound to the target's
// checkpoint carries no matrix of it.
#include "strix/weight/hybrid_rot_lut_overlay.hpp"

namespace strix::ds41::hybrid_rot_lut {

namespace hy = weight::hybrid_rot_lut;


inline constexpr hy::Family kFamily{"deepseek41", "ds41 trellis / FP8 / Q4_K routed banks", hy::classify_gguf_names,
                                    hy::mask(hy::Role::head), 0};

}  // namespace strix::ds41::hybrid_rot_lut

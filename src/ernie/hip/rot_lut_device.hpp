#pragma once
// ERNIE device half of the rot-lut family binding (strix/ernie/rot_lut.hpp): the stage forms this forward evaluates
// from a bound pack (STRIX_ROT_LUT_PACK, opt-in) through the shared device binding (strix/hip_rot_lut_family.hpp).
//
//   head    bound. Head::rows() evaluates the vocabulary projection of every head launch (decode, verify and the last
//           prompt row: at most Head::max_rows rows, never a whole prompt step) with family::project_rows, the integer
//           form of the pack entry, in place of the BF16 lm_head sweep. One numerical identity for every launch: the
//           pack tag. The screened head is a plane of the BF16 matrix, so Head::tokens() declines while a pack is bound
//           and every greedy pick is rows() + the first maximum. The drafter keeps its own lm_head read.
//   dense   not bound (kRotLutStageForms): the dense FFN and the shared expert store BF16-rounded FP32 rows
//           (linear<true>) that the GLU and the pair joins consume as rounded values; the family launch has no rounding
//           epilogue, so this stage needs that trait in the shared launcher first.
//   moe     not bound: the routed sweep reads grouped MXFP4 expert rows through the shared expert-major plan
//           (moe_core/expert_rows_plan.hpp); a rot-lut bank needs a routed launch of the family binding.
// The tensor-parallel pair splits lm_head by rows or keeps it whole per rank with row windows of its own, and has no
// rot-lut form: it declines a consumed stage by name (decline_rot_lut_route).
#include "ernie/hip/rank_device.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/hip_rot_lut_family.hpp"
#include "strix/profile/decline.hpp"

#include <ostream>
#include <string>
#include <string_view>

namespace strix::ernie::device {

// The resident pack of one rank and its bound stages. Keep it alive as long as the rank launches.
class RankRotLut {
public:
    RankRotLut() = default;
    // Uploads the consumed stage classes this rank evaluates and binds them to its forward. A rank without the head
    // (rank 0 of the layer pair) uploads nothing: the pack costs it no device memory.
    RankRotLut(HipRank& rank, const rot_lut_family::Binding& binding, std::ostream& log) {
        if (!binding.consumes(rot_lut_family::Stage::head) || rank.head() == nullptr) return;
        pack_ = ::strix::hip_rot_lut::family::DevicePack::upload(binding);
        for (const auto& entry : pack_.entries()) {
            if (entry.stage != rot_lut_family::Stage::head) continue;
            rank.head()->bind_rot_lut(rank.weights(), entry.matrix.view());
            head_ = true;
            log << "ernie rot-lut head bound tensor=" << entry.tensor << " tag=" << pack_.tag()
                << " device_bytes=" << pack_.device_bytes() << '\n';
        }
    }
    [[nodiscard]] bool head() const noexcept { return head_; }
    [[nodiscard]] const ::strix::hip_rot_lut::family::DevicePack& pack() const noexcept { return pack_; }

private:
    ::strix::hip_rot_lut::family::DevicePack pack_;
    bool head_ = false;
};

// A route with no rot-lut form (the tensor-parallel pair): every stage class the binding would consume stays on the
// incumbent weights, recorded by name.
inline void decline_rot_lut_route(const rot_lut_family::Binding& binding, std::string_view reason, std::ostream& log) {
    for (const auto stage : {rot_lut_family::Stage::head, rot_lut_family::Stage::dense, rot_lut_family::Stage::moe}) {
        if (!binding.consumes(stage)) continue;
        profile::record_decline({std::string(rot_lut_family::kPackEnv) + ":" + std::string(rot_lut_family::stage_name(stage)),
                                 binding.summary.tag, "incumbent", profile::DeclineOrigin::backend, {}, std::string(reason)},
                                log);
    }
}

}  // namespace strix::ernie::device

#pragma once

#include "strix/env_flags.hpp"
#include "strix/profile/all_on_tier.hpp"
#include "strix/serve/resident_append_kind.hpp"

namespace strix::serve {

enum class ResidentDenseRows { automatic, packed, tensor };

struct ResidentDensePolicy {
    static constexpr unsigned short_rows = 32U;
    static constexpr auto exact_control = "STRIX_SERVE_WIDE_DENSE_GEMM";
    static constexpr auto candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE";
    static constexpr auto exact_identity = "resident-wide-dense-gemm@1";
    static constexpr auto candidate_identity = "resident-wide-dense-gemm-candidate@1";

    bool cuda_exact = false;
    bool candidate = false;

    [[nodiscard]] static constexpr ResidentDensePolicy resolve(profile::all_on::Tier tier, bool hip,
                                                               bool exact_enabled, bool candidate_requested) {
        return {!hip && exact_enabled,
                candidate_requested && (tier == profile::all_on::Tier::fast || tier == profile::all_on::Tier::turbo)};
    }

    [[nodiscard]] static ResidentDensePolicy from_env(profile::all_on::Tier tier, bool hip) {
        return resolve(tier, hip, envcfg::flag(exact_control, true, EnvFlagMatch::exact),
                       envcfg::flag(candidate_control, false, EnvFlagMatch::exact));
    }

    // The CUDA FP32 router and the HIP tight-row dot have a different reduction from their GEMM.
    [[nodiscard]] constexpr bool prefers_candidate(unsigned rows) const {
        return candidate && rows > short_rows;
    }

    [[nodiscard]] constexpr bool hip_packed_decode(ResidentAppendKind kind, bool packed,
                                                      bool wide_enabled) const {
        return wide_enabled && packed && kind != ResidentAppendKind::prefill;
    }

    [[nodiscard]] constexpr ResidentDenseRows packed_route(ResidentAppendKind kind, bool packed,
                                                           unsigned rows) const {
        if (!packed || rows <= short_rows) return ResidentDenseRows::automatic;
        if (kind != ResidentAppendKind::prefill && cuda_exact) return ResidentDenseRows::tensor;
        return ResidentDenseRows::packed;
    }
};

}  // namespace strix::serve

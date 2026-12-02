#pragma once

#include "strix/env_flags.hpp"
#include "strix/profile/all_on_tier.hpp"
#include "strix/serve/resident_append_kind.hpp"

namespace strix::serve {

enum class ResidentDenseRows { automatic, packed, tensor, packed_window };

[[nodiscard]] inline bool resident_block_verify_dense_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_BLOCK_VERIFY_DENSE", true, EnvFlagMatch::exact);
    return enabled;
}

struct ResidentDensePolicy {
    static constexpr unsigned short_rows = 32U;
    static constexpr auto cuda_candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM";
    static constexpr auto candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE";
    static constexpr auto cuda_candidate_identity = "resident-wide-dense-gemm-candidate@2";
    static constexpr auto candidate_identity = "resident-wide-dense-gemm-candidate@1";

    bool cuda_candidate = false;
    bool candidate = false;

    [[nodiscard]] static constexpr ResidentDensePolicy resolve(profile::all_on::Tier tier, bool hip,
                                                               bool cuda_requested, bool candidate_requested) {
        const bool lossy = tier == profile::all_on::Tier::fast || tier == profile::all_on::Tier::turbo;
        return {lossy && !hip && cuda_requested, lossy && candidate_requested};
    }

    [[nodiscard]] static ResidentDensePolicy from_env(profile::all_on::Tier tier, bool hip) {
        return resolve(tier, hip, envcfg::flag(cuda_candidate_control, false, EnvFlagMatch::exact),
                       envcfg::flag(candidate_control, false, EnvFlagMatch::exact));
    }

    // The CUDA FP32 router and the HIP tight-row dot have a different reduction from their GEMM.
    [[nodiscard]] constexpr bool prefers_candidate(unsigned rows) const {
        return candidate && rows > short_rows;
    }

    // A padded program must stay in the same numerical regime as its live rows.
    [[nodiscard]] constexpr unsigned graph_width(unsigned live_rows, unsigned width) const noexcept {
        return (cuda_candidate || candidate) && live_rows <= short_rows && width > short_rows ? live_rows : width;
    }

    [[nodiscard]] constexpr bool hip_packed_decode(ResidentAppendKind kind, bool packed,
                                                      bool wide_enabled) const {
        return wide_enabled && packed && kind != ResidentAppendKind::prefill;
    }

    [[nodiscard]] constexpr ResidentDenseRows packed_route(ResidentAppendKind kind, bool packed,
                                                           unsigned rows, bool packed_window = false) const {
        if (!packed || rows <= 1U) return ResidentDenseRows::automatic;
        if (rows <= short_rows)
            return packed_window && kind == ResidentAppendKind::verify ? ResidentDenseRows::packed_window
                                                                       : ResidentDenseRows::automatic;
        if (kind != ResidentAppendKind::prefill && cuda_candidate) return ResidentDenseRows::tensor;
        return ResidentDenseRows::packed;
    }
};

}  // namespace strix::serve

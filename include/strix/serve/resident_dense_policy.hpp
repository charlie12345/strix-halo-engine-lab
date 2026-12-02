#pragma once

#include "strix/env_flags.hpp"
#include "strix/profile/all_on_tier.hpp"
#include "strix/serve/resident_append_kind.hpp"

namespace strix::serve {

enum class ResidentDenseRows { automatic, packed, tensor, packed_window };
enum class ResidentCudaDenseBand { off, all, rows32, rows33_to64 };

[[nodiscard]] inline bool resident_block_verify_dense_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_BLOCK_VERIFY_DENSE", true, EnvFlagMatch::exact);
    return enabled;
}

struct ResidentDensePolicy {
    static constexpr unsigned short_rows = 32U;
    static constexpr unsigned wide_rows = 64U;
    static constexpr auto cuda_candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM";
    static constexpr auto candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE";
    static constexpr auto cuda_candidate_identity = "resident-wide-dense-gemm-candidate@3";
    static constexpr auto candidate_identity = "resident-wide-dense-gemm-candidate@1";

    bool candidate = false;
    ResidentCudaDenseBand cuda_band = ResidentCudaDenseBand::off;
    bool hip = false;

    [[nodiscard]] static constexpr ResidentDensePolicy resolve(profile::all_on::Tier tier, bool hip,
                                                               bool cuda_requested, bool candidate_requested,
                                                               ResidentCudaDenseBand band = ResidentCudaDenseBand::all) {
        const bool lossy = tier == profile::all_on::Tier::fast || tier == profile::all_on::Tier::turbo;
        const bool cuda = lossy && !hip && cuda_requested && band != ResidentCudaDenseBand::off;
        return {lossy && candidate_requested, cuda ? band : ResidentCudaDenseBand::off, hip};
    }

    [[nodiscard]] static ResidentDensePolicy from_env(profile::all_on::Tier tier, bool hip) {
        const auto band = static_cast<ResidentCudaDenseBand>(
            envcfg::choice(cuda_candidate_control, {"0", "1", "32", "64"}, 0));
        return resolve(tier, hip, band != ResidentCudaDenseBand::off,
                       envcfg::flag(candidate_control, false, EnvFlagMatch::exact), band);
    }

    // The HIP tight-row dot and the CUDA FP32 router have their own reduction order.
    [[nodiscard]] constexpr bool prefers_candidate(unsigned rows) const {
        return candidate && rows > short_rows;
    }

    [[nodiscard]] constexpr bool prefers_cuda_router(unsigned rows) const {
        return candidate && !hip && rows >= short_rows && rows <= wide_rows;
    }

    [[nodiscard]] constexpr bool cuda_candidate() const { return cuda_band != ResidentCudaDenseBand::off; }

    [[nodiscard]] constexpr bool prefers_cuda_tensor(unsigned rows) const {
        if (!cuda_candidate() || rows < short_rows || rows > wide_rows) return false;
        if (rows == short_rows) return cuda_band != ResidentCudaDenseBand::rows33_to64;
        return cuda_band != ResidentCudaDenseBand::rows32;
    }

    // A padded program must stay in the same numerical regime as its live rows.
    [[nodiscard]] constexpr unsigned graph_width(unsigned live_rows, unsigned width) const noexcept {
        if (width == 0U) return 0U;
        if (prefers_cuda_tensor(live_rows) != prefers_cuda_tensor(width) ||
            prefers_cuda_router(live_rows) != prefers_cuda_router(width) ||
            (hip && prefers_candidate(live_rows) != prefers_candidate(width)))
            return live_rows;
        return width;
    }

    [[nodiscard]] constexpr bool hip_packed_decode(ResidentAppendKind kind, bool packed,
                                                      bool wide_enabled) const {
        return wide_enabled && packed && kind != ResidentAppendKind::prefill;
    }

    [[nodiscard]] constexpr ResidentDenseRows packed_route(ResidentAppendKind kind, bool packed,
                                                           unsigned rows, bool packed_window = false) const {
        if (!packed || rows <= 1U) return ResidentDenseRows::automatic;
        if (rows <= short_rows && packed_window && kind == ResidentAppendKind::verify)
            return ResidentDenseRows::packed_window;
        if (kind != ResidentAppendKind::prefill && prefers_cuda_tensor(rows)) return ResidentDenseRows::tensor;
        return rows > short_rows ? ResidentDenseRows::packed : ResidentDenseRows::automatic;
    }
};

}  // namespace strix::serve

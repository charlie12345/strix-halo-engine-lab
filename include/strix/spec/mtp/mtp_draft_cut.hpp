#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MTP_DRAFT_CUT_FN __host__ __device__ inline
#else
#define STRIX_MTP_DRAFT_CUT_FN inline
#endif

namespace strix::spec {

// Draft-chain depth cut, decided where the step's draft probability is produced (the draft head's
// argmax finish) so that the chain needs no host wait per step. The decision is the host chain's,
// in the host chain's order:
//   1. confidence policy (--mtp-confidence, FAST/TURBO only): a step whose probability is not
//      >= `below` is dropped, the chain depth becomes `step`;
//   2. minimum probability: on a step before the last, a probability < `minimum` keeps the step and
//      ends the chain, the depth becomes `step + 1`.
// decide() returns 0 to keep drafting, otherwise the new chain depth plus one (0 stays free for "live").
// Proposal scheduling only: the target still decides every emitted token.
struct MtpDraftCut {
    static constexpr std::uint32_t policy = 1U;
    static constexpr std::uint32_t min_probability = 2U;

    float below = 0.0F;
    float minimum = 0.0F;
    std::uint32_t requested = 0;
    std::uint32_t flags = 0;

    [[nodiscard]] STRIX_MTP_DRAFT_CUT_FN bool armed() const { return flags != 0U; }
    [[nodiscard]] STRIX_MTP_DRAFT_CUT_FN std::uint32_t decide(std::uint32_t step, float probability) const {
        if ((flags & policy) != 0U && !(probability >= below)) return step + 1U;
        if ((flags & min_probability) != 0U && step + 1U < requested && probability < minimum) return step + 2U;
        return 0U;
    }
};

// policy_enabled/policy_threshold: MtpConfidenceDepth; min_probability <= 0 leaves that rule off.
[[nodiscard]] inline MtpDraftCut make_mtp_draft_cut(bool policy_enabled, float policy_threshold,
    float min_probability, std::uint32_t requested) {
    MtpDraftCut cut;
    cut.requested = requested;
    if (policy_enabled) {
        cut.below = policy_threshold;
        cut.flags |= MtpDraftCut::policy;
    }
    if (min_probability > 0.0F) {
        cut.minimum = min_probability;
        cut.flags |= MtpDraftCut::min_probability;
    }
    return cut;
}

// Host lookahead of a device-cut chain (STRIX_MTP_DEVICE_CUT_AHEAD): how many launched steps the host keeps
// past the last step it has checked. Every stage of a step after a cut exits at entry on the cut word, so the
// default (0) is the chain depth: the host launches the whole chain and reads the depth once at the end.
// 1..16 keeps a bounded lookahead (values above 16 clamp to 16).
inline constexpr std::uint32_t mtp_device_cut_ahead(long long setting, std::uint32_t depth) noexcept {
    return setting <= 0 ? depth : static_cast<std::uint32_t>(setting > 16 ? 16 : setting);
}
// With `launched` steps enqueued (0..launched-1) of a `requested`-step chain: true when the host must wait for
// step launched - 1 - ahead (or a cut) before launching the next one.
inline constexpr bool mtp_device_cut_waits(std::uint32_t ahead, std::uint32_t launched, std::uint32_t requested) noexcept {
    return launched < requested && launched > ahead;
}

}  // namespace strix::spec

#undef STRIX_MTP_DRAFT_CUT_FN

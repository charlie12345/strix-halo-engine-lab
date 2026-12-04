// Per-family MTP draft forms (hip_mtp_draft_forms_for): Flash Next admits every family, Qwen4 runs fast MoE,
// fast fusion and fast attention with the exact HC mix.
#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"

// TEST-ONLY SHIM, remove at integration: until the fast MoE geometry table lands in hip_mtp_fast_draft.hpp,
// define its two functions here with the agreed contract. Build with -DSTRIX_Q4MTP_FAST_MOE_TABLE_MERGED once it has.
#ifndef STRIX_Q4MTP_FAST_MOE_TABLE_MERGED
namespace strix {
[[nodiscard]] constexpr bool hip_mtp_fast_moe_geometry_supported(const HipMtpFfnGeometry& g) noexcept {
    return (g.hidden==2560U && g.intermediate==640U && g.experts==512U && g.top_k==10U) ||
        (g.hidden==2048U && g.intermediate==512U && g.experts==256U && g.top_k==8U);
}
[[nodiscard]] constexpr std::uint64_t hip_mtp_fast_moe_workspace_floats_for(const HipMtpFfnGeometry& g) noexcept {
    return (static_cast<std::uint64_t>(g.top_k)+1U)*g.intermediate+1U;
}
}  // namespace strix
#endif

#include "strix/spec/mtp/hip_mtp_head_spec.hpp"

#include <cstdio>

namespace {
using strix::HipMtpDraftShape;
using strix::hip_mtp_draft_forms_for;

constexpr HipMtpDraftShape flash_next{2560U,640U,640U,512U,10U,4U,320U,24U,256U};
constexpr HipMtpDraftShape qwen4{2048U,512U,512U,256U,8U,4U,256U,16U,256U};

static_assert(hip_mtp_draft_forms_for(flash_next).all());
static_assert(strix::hip_mtp_fast_moe_workspace_floats_for(strix::hip_mtp_flash_next_ffn)==strix::hip_mtp_fast_moe_workspace_floats);

constexpr auto q4=hip_mtp_draft_forms_for(qwen4);
static_assert(q4.moe && !q4.hyper && q4.fusion && q4.attention && q4.any() && !q4.all());

constexpr HipMtpDraftShape with(HipMtpDraftShape s,std::uint64_t HipMtpDraftShape::* field,std::uint64_t value) {
    s.*field=value;return s;
}
// The shared expert must be as wide as a routed one for the fast MoE.
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::shared_intermediate,1024U)).moe);
// Geometry outside the fast MoE table.
static_assert(!hip_mtp_draft_forms_for(with(flash_next,&HipMtpDraftShape::top_k,8U)).moe);
// HC lowrank 256 at hidden 2560 is not the canonical HC.
static_assert(!hip_mtp_draft_forms_for(with(flash_next,&HipMtpDraftShape::hc_lowrank,256U)).hyper);
// Input fusion: hc in {2,4}, hidden in [32,4096] multiple of 32.
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::hc_count,3U)).fusion);
static_assert(hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::hc_count,2U)).fusion);
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::hidden,8192U)).fusion);
// Attention: heads * head_dim multiple of 32.
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::head_dim,33U)).attention);
static_assert(hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::head_dim,33U)).fusion);
static_assert(!strix::HipMtpDraftForms{}.any());
}  // namespace

int main() {
    const auto f=hip_mtp_draft_forms_for(qwen4);
    if(!f.moe || f.hyper || !f.fusion || !f.attention || !hip_mtp_draft_forms_for(flash_next).all()) {
        std::fprintf(stderr,"mtp draft forms mismatch\n");
        return 1;
    }
    std::printf("mtp draft forms: ok\n");
    return 0;
}

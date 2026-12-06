// Per-family MTP draft forms (hip_mtp_draft_forms_for): Flash Next and Qwen4 admit every family. The HC draft forms
// (one row and the row / batch / prompt-priming kernels) are geometry traits of the core HC list
// (strix/hc_split_geometry.hpp), so Qwen4 2048 x 4 x 256 runs the full fast chain (multi-session draft batch, prime rows).
#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"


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
static_assert(q4.moe && q4.hyper && q4.hyper_rows && q4.fusion && q4.attention && q4.any() && q4.all());
static_assert(hip_mtp_draft_forms_for(flash_next).hyper_rows);

constexpr HipMtpDraftShape with(HipMtpDraftShape s,std::uint64_t HipMtpDraftShape::* field,std::uint64_t value) {
    s.*field=value;return s;
}
// The shared expert must be as wide as a routed one for the fast MoE.
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::shared_intermediate,1024U)).moe);
// Geometry outside the fast MoE table.
static_assert(!hip_mtp_draft_forms_for(with(flash_next,&HipMtpDraftShape::top_k,8U)).moe);
// HC lowrank 256 at hidden 2560 is not the canonical HC.
static_assert(!hip_mtp_draft_forms_for(with(flash_next,&HipMtpDraftShape::hc_lowrank,256U)).hyper);
static_assert(!hip_mtp_draft_forms_for(with(flash_next,&HipMtpDraftShape::hc_lowrank,256U)).hyper_rows);
// The one-row HC form needs the exact split-K geometry (hidden, streams and lowrank).
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::hc_lowrank,320U)).hyper);
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::hc_lowrank,320U)).hyper_rows);
// The Q4G64 HC-down copy follows the same list: [rank][hidden * streams] of each entry.
static_assert(strix::hc_split::admits_down(10240U,320U) && strix::hc_split::admits_down(8192U,256U) &&
              !strix::hc_split::admits_down(8192U,320U) && !strix::hc_split::admits_down(10240U,256U));
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::hc_count,2U)).hyper);
static_assert(!hip_mtp_draft_forms_for(with(qwen4,&HipMtpDraftShape::hidden,4096U)).hyper);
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
    if(!f.moe || !f.hyper || !f.hyper_rows || !f.all() || !f.fusion || !f.attention || !hip_mtp_draft_forms_for(flash_next).all()) {
        std::fprintf(stderr,"mtp draft forms mismatch\n");
        return 1;
    }
    std::printf("mtp draft forms: ok\n");
    return 0;
}

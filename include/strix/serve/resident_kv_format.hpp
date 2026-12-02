#pragma once

#include "strix/env_flags.hpp"
#include "strix/session/kv_precision.hpp"

namespace strix::serve {

// Compact pages have their own arithmetic identity. Enable the candidate
// only after the backend has admitted an explicit paged NVFP4 request.
inline void resolve_resident_kv_layout(session::kv_precision::Resolution& kv, bool paged) {
    if (paged && kv.tier != profile::Name::standard && kv.precision == session::kv_precision::Precision::nvfp4 &&
        kv.source == session::kv_precision::Source::explicit_option &&
        envcfg::flag("STRIX_SERVE_KV_NVFP4_COMPACT", false, EnvFlagMatch::exact))
        kv.form = ::strix::kv::name(::strix::kv::Form::nvfp4_g16_paged);
}

[[nodiscard]] inline kv::Form resident_nvfp4_form(const session::kv_precision::Resolution& resolution) {
    return resolution.form == kv::name(kv::Form::nvfp4_g16_paged)
        ? kv::Form::nvfp4_g16_paged : kv::Form::nvfp4_g16_row;
}

[[nodiscard]] inline std::string_view resident_kv_layout_name(
    const session::kv_precision::Resolution& resolution, bool paged) {
    if (!paged) return "linear";
    return resident_nvfp4_form(resolution) == kv::Form::nvfp4_g16_paged ? "paged16" : "paged128";
}

}  // namespace strix::serve

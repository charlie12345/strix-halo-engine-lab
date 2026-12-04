#pragma once

#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"

#include <cstdio>

namespace strix::attn_core::paged_kv {

constexpr bool can_fuse_store(kv::Form form) {
    return form == kv::Form::int8_token || form == kv::Form::int4_g16 || form == kv::Form::nvfp4_g16_paged;
}

inline bool fused_store_enabled() {
    static const bool enabled = envcfg::flag("STRIX_PAGED_KV_FUSED_STORE", true, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr bool hip_paged_4bit(kv::Form form) {
    return form == kv::Form::int4_g16 || form == kv::Form::nvfp4_g16_paged;
}

inline bool hip_paged_4bit_store_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_PAGED_4BIT_STORE", true, EnvFlagMatch::exact);
    return enabled;
}

inline bool hip_visit_store_enabled(kv::Form form, unsigned dim) {
    return (form == kv::Form::int8_token ||
            (hip_paged_4bit(form) && dim == 128U && hip_paged_4bit_store_enabled())) &&
           fused_store_enabled();
}

template <kv::Form Form>
inline constexpr const char* hip_paged_receipt = Form == kv::Form::int8_token ? "strix-hip-paged-int8/v1" :
    Form == kv::Form::int4_g16 ? "strix-hip-paged-int4/v1" : "strix-hip-paged-nvfp4/v1";

enum class HipStore { validate_write, fused_append, fused_prepare };

template <kv::Form Form, HipStore Store>
inline void note_hip_store() {
    constexpr const char* kernel = Store == HipStore::fused_prepare ? "prepare" :
                                  Store == HipStore::fused_append ? "append" : "validate-write";
    static const int receipt = std::fprintf(stderr,
        "%s op=store kernel=%s store_launches=%u event=enqueue\n", hip_paged_receipt<Form>,
        kernel, Store == HipStore::fused_prepare ? 0U : Store == HipStore::fused_append ? 1U : 2U);
    static_cast<void>(receipt);
}

template <kv::Form Form>
inline void note_hip_visit_store() {
    static const int receipt = std::fprintf(stderr,
        "%s op=store scope=visit before=split-kv-batches event=enqueue\n", hip_paged_receipt<Form>);
    static_cast<void>(receipt);
}

} // namespace strix::attn_core::paged_kv

#pragma once

#include "strix/env_flags.hpp"

#include <cstdio>

namespace strix::attn_core::paged_kv {

inline bool fused_store_enabled() {
    static const bool enabled = envcfg::flag("STRIX_PAGED_KV_FUSED_STORE", true, EnvFlagMatch::exact);
    return enabled;
}

enum class Int8Store { validate_write, fused_append, fused_prepare };

template <Int8Store Store>
inline void note_hip_int8_store() {
    constexpr const char* kernel = Store == Int8Store::fused_prepare ? "prepare" :
                                  Store == Int8Store::fused_append ? "append" : "validate-write";
    static const int receipt = std::fprintf(stderr,
        "strix-hip-paged-int8/v1 op=store kernel=%s store_launches=%u event=enqueue\n",
        kernel, Store == Int8Store::fused_prepare ? 0U : Store == Int8Store::fused_append ? 1U : 2U);
    static_cast<void>(receipt);
}

inline void note_hip_int8_visit_store() {
    static const int receipt = std::fprintf(stderr,
        "strix-hip-paged-int8/v1 op=store scope=visit before=split-kv-batches event=enqueue\n");
    static_cast<void>(receipt);
}

} // namespace strix::attn_core::paged_kv

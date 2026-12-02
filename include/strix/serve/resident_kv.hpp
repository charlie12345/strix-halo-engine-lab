#pragma once

#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/env_flags.hpp"

namespace strix::serve {

// Used by both native bindings before allocating tapes and by the runtime
// itself when admitting the graph or mixed transaction.
[[nodiscard]] inline bool resident_kv_windows_supported(kv::Form form, bool paged, bool host_tail) noexcept {
    if (host_tail) return false;
    if (!paged) return form == kv::Form::bf16;
    static const bool enabled = env_flag_default_on("STRIX_RESIDENT_PAGED_GRAPH");
    return enabled && attn::kv_grouped_rows::supported(form);
}

// The chained draft/verify graph has a narrower KV contract than standalone windows on CUDA.
[[nodiscard]] inline bool resident_draft_graph_kv_supported(kv::Form form, bool paged, bool host_tail,
                                                            bool cuda) noexcept {
    return (!cuda || form == kv::Form::bf16) && resident_kv_windows_supported(form, paged, host_tail);
}

}  // namespace strix::serve

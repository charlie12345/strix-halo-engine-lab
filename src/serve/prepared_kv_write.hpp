#pragma once

#include "strix/attn/cache_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"
#include "strix/serve/resident_append_kind.hpp"

#include <cstdint>

namespace strix::attn_core {

struct PreparedKvDestination {
    std::uint16_t* keys{};
    std::uint16_t* values{};
    unsigned slots{};
    bool wrapped{};
    unsigned* failure{};

    [[nodiscard]] bool admits(unsigned position) const noexcept {
        return keys && values && keys != values && slots != 0U && (wrapped || position < slots);
    }
};

// Owned by the caller of prepare and consumed by the corresponding append on
// the same stream. A declined producer leaves the regular KV store in place.
struct PreparedKvWrite {
    PreparedKvDestination destination{};
    bool written{};
};

template <class VisitCache>
[[nodiscard]] PreparedKvWrite bind_prepared_kv_write(
    const VisitCache& cache, serve::ResidentAppendKind kind, unsigned rows, unsigned position,
    unsigned* failure, bool indirect = false) {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SHORT_CONV_KV_WRITE", true, EnvFlagMatch::exact);
    if (!enabled || kind == serve::ResidentAppendKind::prefill || rows != 1U || indirect ||
        cache.pages || cache.host_keys || cache.form != kv::Form::bf16) return {};
    const PreparedKvDestination destination{cache.keys, cache.values, cache.slots, cache.wrapped, failure};
    if (!destination.admits(position)) return {};
    return {destination};
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ std::size_t prepared_kv_offset(const PreparedKvDestination& a, unsigned width,
                                                         unsigned position) {
    return attn::cache_rows::row_offset({width, a.wrapped ? a.slots : 0U}, position);
}

__device__ __forceinline__ bool prepared_kv_position_valid(const PreparedKvDestination& a, unsigned position) {
    if (a.wrapped || position < a.slots) return true;
    if (threadIdx.x == 0U && a.failure) atomicOr(a.failure, 1U);
    return false;
}
#endif

}  // namespace strix::attn_core

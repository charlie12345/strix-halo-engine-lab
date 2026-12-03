#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/width_graph_lru.hpp"
#include "strix/serve/resident_append_kind.hpp"

#include <cstdint>
#include <span>
#include <utility>

namespace strix::serve {

[[nodiscard]] inline bool speculative_replay_enabled(profile::Name tier) {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SPECULATIVE_REPLAY", false, EnvFlagMatch::exact);
    return enabled && (tier == profile::Name::fast || tier == profile::Name::turbo);
}

[[nodiscard]] inline bool speculative_replay_trace() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SPECULATIVE_REPLAY_TRACE", false, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr std::uint64_t kIndirectDraftShape = std::uint64_t{1} << 62U;

// Draft passes retain the eager block and head widths. A shape names their
// lane count and ordered head depths; the lane identities live in device data.
inline constexpr std::size_t kReplayDraftPasses = 7U;

[[nodiscard]] constexpr std::uint64_t indirect_draft_shape(unsigned lanes, std::span<const unsigned> depths) {
    if (lanes == 0U || lanes > 65535U || depths.empty() || depths.size() > kReplayDraftPasses) return 0U;
    auto shape = kIndirectDraftShape | lanes;
    unsigned shift = 16U;
    for (const auto depth : depths) {
        if (depth == 0U || depth > 63U) return 0U;
        shape |= std::uint64_t{depth} << shift;
        shift += 6U;
    }
    return shape;
}

[[nodiscard]] constexpr bool is_indirect_draft_shape(std::uint64_t shape) {
    return (shape & kIndirectDraftShape) != 0U;
}

struct StagedDraftReplayKey {
    unsigned blocks;
    unsigned depth;
    std::uint64_t target;
    std::uint64_t weights = 0U;
    std::uint64_t launch = 0U;
    bool sampled = false;
    ResidentDraftProjectionBinding projection{};
    ResidentDraftLaunchBinding native_projection{};
    bool operator==(const StagedDraftReplayKey&) const = default;
};

enum class SpeculativeReplayResult { capture, replay, capacity, capture_failed, unavailable, binding_mismatch };

[[nodiscard]] constexpr const char* speculative_replay_result(SpeculativeReplayResult result) {
    switch (result) {
    case SpeculativeReplayResult::capture: return "capture:new-key";
    case SpeculativeReplayResult::replay: return "replay";
    case SpeculativeReplayResult::capacity: return "eager:key-capacity";
    case SpeculativeReplayResult::capture_failed: return "eager:capture-failed";
    case SpeculativeReplayResult::unavailable: return "eager:key-unavailable";
    case SpeculativeReplayResult::binding_mismatch: return "eager:binding-mismatch";
    }
    return "eager:unknown";
}

// Populate lazily from real work. A burst of novel shapes cannot evict useful
// executables or cause repeated recording. Failed entries occupy their slot
// too, so a failed binding is tried only once for this owner and launch epoch.
template <class Key, class Backend, std::size_t Capacity>
class SpeculativeReplayCache {
    struct Entry {
        Backend backend;
        bool attempted = false;
        bool installed = false;
    };

public:
    template <class Submit>
    SpeculativeReplayResult submit(const Key& key, Submit&& submit_graph) {
        if (cache_.size() == Capacity && !cache_.most_recent_if([&](const Key& seen) { return seen == key; }))
            return SpeculativeReplayResult::capacity;
        auto& entry = cache_.touch(key);
        if (entry.attempted && !entry.installed) return SpeculativeReplayResult::unavailable;
        const auto before = [&] {
            if constexpr (requires { entry.backend.instantiations(); }) return entry.backend.instantiations();
            else return unsigned{entry.installed};
        }();
        entry.attempted = true;
        entry.installed = submit_graph(entry.backend);
        if (!entry.installed) return SpeculativeReplayResult::capture_failed;
        if constexpr (requires { entry.backend.instantiations(); })
            return entry.backend.instantiations() != before ? SpeculativeReplayResult::capture : SpeculativeReplayResult::replay;
        return before != 0U ? SpeculativeReplayResult::replay : SpeculativeReplayResult::capture;
    }

    // A physical round bucket owns one executable. A binding that would
    // change its launches can still run eagerly without evicting it.
    template <class SameBucket, class Submit>
    SpeculativeReplayResult submit_bound(const Key& key, SameBucket&& same_bucket, Submit&& submit_graph) {
        if (cache_.most_recent_if([&](const Key& seen) { return same_bucket(seen, key) && seen != key; }))
            return SpeculativeReplayResult::binding_mismatch;
        return submit(key, std::forward<Submit>(submit_graph));
    }

    void reset(std::uint64_t epoch) {
        if (epoch_ == epoch) return;
        cache_.clear();
        epoch_ = epoch;
    }

private:
    exec::WidthGraphLru<Key, Entry, Capacity> cache_;
    std::uint64_t epoch_ = 0U;
};

[[nodiscard]] constexpr bool speculative_replay_launched(SpeculativeReplayResult result) {
    return result == SpeculativeReplayResult::capture || result == SpeculativeReplayResult::replay;
}

}  // namespace strix::serve

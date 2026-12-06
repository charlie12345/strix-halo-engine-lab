#pragma once

#include "strix/env_flags.hpp"

#include <array>
#include <cstdint>

namespace strix::spec {

inline constexpr char mtp_resident_window_env[] = "STRIX_MTP_RESIDENT_WINDOW";

[[nodiscard]] inline bool mtp_resident_window_enabled() {
    static const bool enabled = envcfg::flag(mtp_resident_window_env, false, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr char mtp_window_graph_env[] = "STRIX_MTP_WINDOW_GRAPH";

[[nodiscard]] inline bool mtp_window_graph_enabled() {
    static const bool enabled = envcfg::flag(mtp_window_graph_env, false, EnvFlagMatch::exact);
    return enabled;
}

struct MtpResidentWindowLimits {
    std::uint32_t drafts = 0;
    std::uint32_t budget = 0;
    std::uint64_t position = 0;
    std::uint64_t capacity = 0;
    bool history_available = false;
};

// Only full, admitted owners. Tails and missing owners keep the eager verifier.
[[nodiscard]] constexpr bool mtp_resident_window_fits(
    std::uint32_t rows, const MtpResidentWindowLimits& limits) noexcept {
    return (rows == 2U || rows == 4U || rows == 8U) && limits.history_available &&
        limits.position < limits.capacity && rows <= limits.capacity - limits.position &&
        rows <= limits.budget && rows - 1U <= limits.drafts;
}

struct MtpWindowGraphKey {
    std::uint32_t rows = 0;
    std::uint32_t vocabulary_rows = 0;
    // Launchers in the eager graph bind the actual frontier in scalar kernel
    // arguments. Equal context buckets alone never justify reuse.
    std::uint64_t position = 0;
    std::uint64_t capacity = 0;
    std::uint64_t execution = 0;
    std::uint64_t kernel_plan = 0;
    std::uint64_t allocation_generation = 0;
    std::array<std::uintptr_t, 5> bindings{};
    std::uint32_t pending = 0;
    std::uint64_t continuation_epoch = 0;
    friend bool operator==(const MtpWindowGraphKey&, const MtpWindowGraphKey&) = default;
};

enum class MtpWindowGraphAction { eager, capture, replay };

[[nodiscard]] constexpr MtpWindowGraphAction mtp_window_graph_action(bool admitted,
    const MtpWindowGraphKey* installed, const MtpWindowGraphKey& wanted) noexcept {
    if (!admitted) return MtpWindowGraphAction::eager;
    if (!installed) return MtpWindowGraphAction::capture;
    return *installed == wanted ? MtpWindowGraphAction::replay : MtpWindowGraphAction::eager;
}

} // namespace strix::spec

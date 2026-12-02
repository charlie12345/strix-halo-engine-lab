#pragma once

#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"

#include <algorithm>
#include <cstdint>

namespace strix::serve {

// Keep HIP opt-in until its served window shapes have an identity and speed receipt.
[[nodiscard]] inline bool resident_window_programs_requested(const char* setting, bool hip) {
    return envcfg::flag(setting, !hip, EnvFlagMatch::exact);
}

// The cache is private to the decoder and its loaded weight images. KV
// placement and the visit range describe the device operands of a window.
// Width and the physical tape, history and head bindings are keyed separately.
struct ResidentWindowGeometry {
    kv::Form kv_form;
    unsigned page_rows;
    unsigned visit_first;
    unsigned visit_last;
    std::uint64_t launch_epoch;
    bool operator==(const ResidentWindowGeometry&) const = default;
};

[[nodiscard]] constexpr unsigned resident_taped_window_limit(unsigned verify_rows, unsigned tape_rows,
                                                               unsigned context, unsigned lane_rows) noexcept {
    return std::min({verify_rows, tape_rows, context, lane_rows});
}

}  // namespace strix::serve

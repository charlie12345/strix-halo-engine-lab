#pragma once
// Shared slot-window contract of the cohort layer (serve::FixedKvCohort decoders).
// A decoder that stages several lanes' windows in one pass (stage_slot_rows / commit_slot_rows) or runs one decode
// row per lane (decode_slots) checks the same geometry: every slot in range, each window 1..max_window rows, no slot
// twice in one pass, the rows matching the tokens and the picks, 1..max_rows rows per pass, and per commit one kept
// count per window of at most its rows. These checks live here once; an engine decoder keeps only its own state
// checks (live slot, capacity) and its device hooks. Host bookkeeping only: no ids or device state depend on it.
#include "strix/session/slot_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

struct SlotWindowLimits {
    std::uint32_t slots = 0;       // valid slots are 0 .. slots - 1
    std::uint32_t max_window = 1;  // rows of one lane's window
    std::uint32_t max_rows = 1;    // rows of one pass over all lanes
};

namespace slot_windows_detail {
[[noreturn]] inline void refuse(std::string_view who, const char* what) {
    std::string message(who);
    message += ": ";
    message += what;
    throw std::invalid_argument(message);
}
}  // namespace slot_windows_detail

inline void check_slot_index(std::string_view who, std::uint32_t slot, std::uint32_t slots) {
    if (slot < slots) return;
    std::string message(who);
    message += ": slot out of range";
    throw std::out_of_range(message);
}

// The windows of one mixed pass; returns the pass's rows (the sum of the windows' rows).
inline std::size_t check_slot_windows(std::string_view who, std::span<const session::SlotRows> lanes,
                                      std::size_t tokens, std::size_t top, SlotWindowLimits limits) {
    std::size_t rows = 0;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        check_slot_index(who, lanes[i].slot, limits.slots);
        if (lanes[i].rows == 0U || lanes[i].rows > limits.max_window)
            slot_windows_detail::refuse(who, "a window of 1..max_slot_window() rows");
        for (std::size_t j = 0; j < i; ++j)
            if (lanes[j].slot == lanes[i].slot) slot_windows_detail::refuse(who, "two windows of one slot");
        rows += lanes[i].rows;
    }
    if (rows == 0U || rows != tokens || rows != top || rows > limits.max_rows)
        slot_windows_detail::refuse(who, "staged rows do not match the windows");
    return rows;
}

// One decode row per lane.
inline void check_slot_decode(std::string_view who, std::span<const std::uint32_t> slots, std::size_t tokens,
                              std::size_t top, SlotWindowLimits limits) {
    if (slots.empty() || slots.size() != tokens || slots.size() != top || slots.size() > limits.max_rows)
        slot_windows_detail::refuse(who, "decode rows do not match the lanes");
    for (std::size_t i = 0; i < slots.size(); ++i) {
        check_slot_index(who, slots[i], limits.slots);
        for (std::size_t j = 0; j < i; ++j)
            if (slots[j] == slots[i]) slot_windows_detail::refuse(who, "two decode rows of one slot");
    }
}

// One kept count per staged window, each at most the window's rows.
inline void check_slot_keeps(std::string_view who, std::span<const session::SlotRows> lanes,
                             std::span<const std::uint32_t> keep) {
    if (keep.size() != lanes.size()) slot_windows_detail::refuse(who, "one kept count per staged window");
    for (std::size_t i = 0; i < lanes.size(); ++i)
        if (keep[i] > lanes[i].rows) slot_windows_detail::refuse(who, "kept rows past the window");
}

}  // namespace strix::serve

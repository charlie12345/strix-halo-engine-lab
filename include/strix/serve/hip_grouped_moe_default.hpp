#pragma once

// Load-time FAST default for the HIP grouped BF16 expert decode and its sparse pretile image.
//
// Measured basis (private receipts): gate v2 WM (grouped BF16 expert decode, identity
// grouped-bf16-expert-decode-v2) FAST PASS strict, replay + free, 36 windows, 0 failing; the sparse
// pretile image computes the same ids as the grouped decode it re-lays out (B2 rows, ids == W2 every
// cell, EXACT unchanged) and costs one resident copy of the NVFP4 expert banks (12.81 GiB on Inkling).
//
// One decision per process, taken once at load from the device, the backend and the memory left for the
// KV/slot plan; never per width or per live lane. Order: grouped + pretile when memory admits it,
// otherwise grouped without pretile, otherwise the packed R1 incumbent. Each decline is printed with its
// reason. An explicit setting (environment or CLI) always wins over the profile default; EXACT never
// reaches this resolver (the profile row has no default column there).

#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>

namespace strix::serve {

inline constexpr std::string_view kHipPretileSwitch = "STRIX_HIP_MOE_SPARSE_PRETILE";

struct HipGroupedMoeInputs {
    bool profile_default = false;   // the FAST column asked for it (no explicit setting)
    std::string_view backend{};     // "hip" / "cuda"
    bool grouped_device = false;    // the device has the grouped BF16 decode target (RDNA3/3.5)
    bool packed_route = false;      // the served route is packed decode (the grouped target replaces it)
    int explicit_pretile = -1;      // -1 unset, 0 forced off, 1 forced on
    std::uint64_t pretile_bytes = 0;  // resident bytes the pretile image needs (0: unknown / not eligible)
    std::uint64_t free_bytes = 0;     // free device bytes when the image would be allocated
    std::uint64_t reserve_bytes = 0;  // bytes the KV/slot plan still needs after the image
};

struct HipGroupedMoeDecision {
    bool grouped = false;
    bool pretile = false;
    std::string identity;  // one load-time identity for the whole server
    std::string decline;   // empty: nothing declined
};

// Grouped half: decided before the decoder exists (backend, device, route).
[[nodiscard]] inline HipGroupedMoeDecision resolve_hip_grouped_moe(const HipGroupedMoeInputs& in) {
    HipGroupedMoeDecision out;
    if (!in.profile_default) return out;
    if (in.backend != "hip") out.decline = "fast default is HIP-only (no CUDA gate v2 receipt)";
    else if (!in.grouped_device) out.decline = "device has no grouped BF16 decode target";
    else if (!in.packed_route) out.decline = "served route is not packed decode";
    out.grouped = out.decline.empty();
    out.identity = out.grouped ? "grouped-bf16" : "packed-r1";
    return out;
}

// Pretile half: decided once the expert banks are resident and the KV/slot need is known.
[[nodiscard]] inline HipGroupedMoeDecision resolve_hip_pretile(const HipGroupedMoeInputs& in,
                                                               HipGroupedMoeDecision grouped) {
    grouped.pretile = false;
    if (!grouped.grouped && in.explicit_pretile != 1) return grouped;
    if (in.explicit_pretile == 0) {
        grouped.decline = "pretile forced off";
    } else if (in.explicit_pretile == 1) {
        grouped.pretile = true;
    } else if (in.pretile_bytes == 0U) {
        grouped.decline = "pretile image not eligible (no NVFP4 expert bank)";
    } else if (in.free_bytes < in.pretile_bytes || in.free_bytes - in.pretile_bytes < in.reserve_bytes) {
        grouped.decline = "pretile needs " + std::to_string(in.pretile_bytes) + " B, free " +
                          std::to_string(in.free_bytes) + " B, KV/slot reserve " + std::to_string(in.reserve_bytes) + " B";
    } else {
        grouped.pretile = true;
    }
    if (grouped.pretile) grouped.identity += "+pretile";
    return grouped;
}

// Process-wide load-time pretile decision read by the HIP kernels' selector. Set once before the first read;
// later calls with a different value are refused (one identity for the whole server).
namespace hip_pretile_load {
inline std::atomic<int>& state() {
    static std::atomic<int> value{-1};
    return value;
}
inline bool bind(bool on) {
    int expected = -1;
    if (state().compare_exchange_strong(expected, on ? 1 : 0)) return true;
    return expected == (on ? 1 : 0);
}
[[nodiscard]] inline bool enabled() { return state().load() == 1; }
}  // namespace hip_pretile_load

[[nodiscard]] inline int explicit_switch(const char* text) {
    if (text == nullptr || *text == '\0') return -1;
    return std::string_view{text} == "1" ? 1 : 0;  // EnvFlagMatch::exact: only "1" is on
}

}  // namespace strix::serve

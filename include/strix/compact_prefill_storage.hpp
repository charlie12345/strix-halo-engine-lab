#pragma once

// Build capability of the BF16 prefill workspace levers STRIX_QPF2K_COMPACT_INPUTS (QSA input projections and query
// reads) and STRIX_GDN_PREFILL_BF16_WORKSPACE (GDN QKV / Z rows). Both stay opt-in until device identity and timing
// qualify them. Off (the default, -DSTRIX_HIP_COMPACT_PREFILL_STORAGE=OFF): their kernel forms are not instantiated,
// the FP32 kernels compile to the code they had before the levers existed (same registers and scratch), and requesting
// either lever is refused when the launch is prepared.
#ifndef STRIX_HIP_COMPACT_PREFILL_STORAGE
#define STRIX_HIP_COMPACT_PREFILL_STORAGE 0
#endif

namespace strix {

inline constexpr bool kCompactPrefillStorage = STRIX_HIP_COMPACT_PREFILL_STORAGE != 0;

// Segment m of a compact-segment mask holds BF16 bits. Constant false without the build capability.
constexpr bool compact_prefill_segment(unsigned mask, unsigned m) noexcept {
    return kCompactPrefillStorage && ((mask >> m) & 1U) != 0U;
}

}  // namespace strix

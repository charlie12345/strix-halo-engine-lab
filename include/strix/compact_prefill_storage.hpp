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

// Admission of one BF16 prefill workspace lever against the build capability. The plan resolves it before any launch
// is prepared, so a request the binary cannot serve is refused at plan time with the option named; an explicit request
// is never silently dropped to the FP32 form. Shared by the QSA (STRIX_QPF2K_COMPACT_INPUTS) and GDN
// (STRIX_GDN_PREFILL_BF16_WORKSPACE) levers.
enum class CompactPrefillAdmission : unsigned char { off, admitted, refused_build };

constexpr CompactPrefillAdmission compact_prefill_admission(bool requested, bool built = kCompactPrefillStorage) noexcept {
    return !requested ? CompactPrefillAdmission::off :
        built ? CompactPrefillAdmission::admitted : CompactPrefillAdmission::refused_build;
}
constexpr const char* compact_prefill_admission_name(CompactPrefillAdmission admission) noexcept {
    return admission == CompactPrefillAdmission::admitted ? "admitted" :
        admission == CompactPrefillAdmission::refused_build ? "refused_build" : "off";
}
inline constexpr const char* kCompactPrefillStorageOption = "-DSTRIX_HIP_COMPACT_PREFILL_STORAGE=ON";

}  // namespace strix

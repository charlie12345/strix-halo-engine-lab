#pragma once

#include "strix/spec/mtp/hip_mtp_resources.hpp"

#include <span>
#include <string_view>

namespace strix {

// The sidecar adapter resolves model tensors and verifies its native geometry.
// Device ownership, draft advancement and target settlement use the common runtime.
struct HipMtpHeadSpec {
    std::span<const MtpDraftPlanStep,11U> steps;
    std::string_view cost_engine;
    MtpNativeTensorViews (*bind_tensors)(const ModelManifest& sidecar, const ModelRuntimeBinding& sidecar_runtime,
        const ModelManifest& target, const ModelRuntimeBinding& target_runtime, const MtpSharedTargetBinding&);
    void (*validate_rotary)(const ModelContract&, bool require_device_payload);
    void (*validate_fast_moe)(const ModelContract&);
    void (*validate_fast_hyper_mix)(const ModelContract&);
    // Whether the draft-only fast kernels (fast MoE, split-K HC) are specialised for this geometry. When they are
    // not, a requested fast draft chain runs the exact draft kernels instead (proposals only; verification and
    // every emitted token are unchanged), announced by one receipt line.
    bool (*fast_draft_admitted)(const ModelContract&);
};

[[nodiscard]] const HipMtpHeadSpec& hip_mtp_sidecar_head_spec() noexcept;

}  // namespace strix

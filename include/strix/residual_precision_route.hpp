#pragma once
// Route admission of the FP32 residual layout (profile row decode_f32_residual: FP32 hyper-connection streams and an
// FP32 router input, HipResidualPrecision on HIP). Backend-neutral and host-only: the command line, the HTTP server and
// MTP describe their decode as a RouteShape and resolve it here, so the same model, tier and lever value give the same
// decision on every entry. A route admits the layout only when every row it decodes runs the serial single-row
// organisation that carries it; any organisation that reads the canonical streams itself or decodes several rows at
// once keeps the canonical storage and names itself as the reason. Off is the default and keeps every byte.
#include <cstdint>
#include <string_view>

namespace strix::residual_precision {

inline constexpr std::string_view kRow = "decode_f32_residual";
inline constexpr std::string_view kIdentity = "fp32-residual-router-v1";
// Tag appended to caller identities (MTP golden key, cache family argv) only while the layout is on.
inline constexpr std::string_view kIdentityTag = "f32r";

enum class Backend : std::uint8_t { hip, cuda };

// The organisations of one decode route that touch the residual streams or the router input.
struct RouteShape {
    Backend backend = Backend::hip;
    bool parallel_hyper_mix = false;      // FP32 router copy exists only on the parallel HC mixer
    bool deferred_hc_norm = false;        // split-K deferred normalisation reads the raw canonical streams
    bool hc_next_tile_prefetch = false;   // next-tile projection prefetch reads the raw canonical streams
    bool fast_prompt_components = false;  // fast prompt components share the decode launchers
    bool known_prefix_window = false;     // window owners build canonical multi-row launchers
    bool known_prefix_prefill_rows = false;
    bool prompt_lookup = false;           // prompt-lookup verify windows
    bool http_serve = false;              // entry only: never a reason by itself
    bool http_batch_slots = false;        // HTTP batch runner decodes its slots as rows of one pass
    bool mtp = false;                     // entry only: serial MTP verify is a serial forward per drafted row
    bool mtp_target_windows = false;      // MTP target verify windows (multi-row verify)
    bool mtp_cohort = false;              // MTP cohort rows
};

enum class Outcome : std::uint8_t { off, admitted, declined };

struct Decision {
    Outcome outcome = Outcome::off;
    std::string_view route;   // entry and organisation that decided ("cli-serial", "http-mtp-serial", ...)
    std::string_view reason;  // declined: the organisation that keeps the canonical storage; otherwise empty
    [[nodiscard]] constexpr bool fp32() const noexcept { return outcome == Outcome::admitted; }
    friend constexpr bool operator==(const Decision&, const Decision&) = default;
};

[[nodiscard]] constexpr std::string_view route_name(const RouteShape& shape) noexcept {
    if (shape.backend == Backend::cuda) return shape.http_serve ? "cuda-http" : "cuda-cli";
    if (shape.http_serve) return shape.mtp ? "http-mtp-serial" : "http-serial";
    return shape.mtp ? "cli-mtp-serial" : "cli-serial";
}

// First organisation of the route that keeps the canonical storage, or empty when the route carries the FP32 layout.
// The first eight reasons keep the words of the earlier decline notes.
[[nodiscard]] constexpr std::string_view decline_reason(const RouteShape& s) noexcept {
    if (s.backend == Backend::cuda) return "the CUDA Qwen HC and router kernels (BF16 streams; no FP32 stream trait yet)";
    if (!s.parallel_hyper_mix) return "the serial HC mixer";
    if (s.deferred_hc_norm) return "the deferred HC normalisation";
    if (s.hc_next_tile_prefetch) return "the HC next-tile prefetch";
    if (s.fast_prompt_components) return "the fast prompt components";
    if (s.known_prefix_window) return "the known-prefix window";
    if (s.known_prefix_prefill_rows) return "the known-prefix prefill rows";
    if (s.prompt_lookup) return "prompt-lookup windows";
    if (s.http_batch_slots) return "the HTTP batch slots (multi-row decode)";
    if (s.mtp_cohort) return "the MTP cohort rows (multi-row decode)";
    if (s.mtp_target_windows) return "the MTP target verify windows (multi-row verify)";
    return {};
}

// requested = the resolved row value is on (the tier check already ran in the option resolver).
[[nodiscard]] constexpr Decision resolve(bool requested, const RouteShape& shape) noexcept {
    if (!requested) return {Outcome::off, route_name(shape), {}};
    const auto reason = decline_reason(shape);
    return {reason.empty() ? Outcome::admitted : Outcome::declined, route_name(shape), reason};
}

}  // namespace strix::residual_precision

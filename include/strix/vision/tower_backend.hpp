#pragma once
// Where the image tower of a served family runs: the device runner of the build or the shared FP32 host reference.
// One rule for every family whose service can run both (host code, no device symbol):
//   the host reference   when the binary links no device tower, when STRIX_VISION_CPU=1, when the caller's tier is
//                        its bitwise reference class (EXACT, a baseline run) or when the device runner does not take
//                        the tower's shape;
//   the device tower     otherwise.
// The two backends are different arithmetic identities (EncoderBackend::arithmetic(): "vision-ref-f32" against the
// runner's "vision-f16-..." string), so their rows never share an embed cache entry and a receipt states which one
// produced them. The device tower is class FAST: it is not bitwise the host reference.
#include "strix/env_flags.hpp"
#include "strix/vision/adapter.hpp"
#include "strix/vision/encoder.hpp"

#include <functional>
#include <memory>
#include <string>
#include <utility>

namespace strix::vision {

// STRIX_VISION_CPU=1: the host reference tower on a build that links a device tower (the off switch of the device
// tower; default 0). Read where a service resolves its tower, once per start.
inline bool tower_cpu_from_env() { return envcfg::flag("STRIX_VISION_CPU", false); }

struct TowerRequest {
    bool device_linked = false;   // the binary links a device tower (its factory exists)
    bool reference_tier = false;  // the caller's tier keeps the bitwise reference arithmetic (EXACT, baseline)
    bool cpu = false;             // tower_cpu_from_env()
};
struct TowerChoice {
    bool device = false;
    std::string reason;  // one clause for the startup line and the effective configuration
};

// `supported`: the shape test of the linked device runner (HIP: hip_supported).
inline TowerChoice choose_tower(const EncoderConfig& config, const TowerRequest& request,
                                bool (*supported)(const EncoderConfig&, std::string*) = &hip_supported) {
    if (!request.device_linked) return {false, "this build links no device tower"};
    if (request.cpu) return {false, "STRIX_VISION_CPU=1"};
    if (request.reference_tier) return {false, "the exact profile keeps the FP32 host reference"};
    std::string why;
    if (!supported(config, &why)) return {false, "the device runner does not take this tower: " + why};
    return {true, "device tower (class FAST)"};
}

// What a tower that is not resident leaves to its first image: the weight upload and its rollback. Both empty for a
// resident tower and for the host reference. A service hands them to its media bridge
// (ApiMediaOptions::on_first_encode / on_first_encode_failure); a tool calls `load` before its one encode. The owner
// of the backend keeps it alive for as long as the hooks can run.
struct TowerLazyLoad {
    std::function<void()> load;      // may throw; retried by the next image
    std::function<void()> rollback;  // must not throw
};

// Builds the device tower of an adapter: constructed from adapter.config() and adapter.device_options(); resident
// (weights uploaded, projector panels and workspace prepared, optional warm-up) or lazy through TowerLazyLoad.
// Supplied by the binary that links the runner (strix/vision/hip_tower.hpp: make_hip_tower).
using DeviceTowerFactory =
    std::function<std::unique_ptr<EncoderBackend>(VisionAdapter&, const EncoderWeights&, TowerLazyLoad&)>;

// The backend a service binds: the device tower when chosen and a factory is given, else the host reference.
// The weights outlive the backend.
inline std::unique_ptr<EncoderBackend> make_tower_backend(VisionAdapter& adapter, const EncoderWeights& weights,
                                                          const TowerChoice& choice, const DeviceTowerFactory& device,
                                                          TowerLazyLoad& lazy) {
    lazy = {};
    if (choice.device && device) return device(adapter, weights, lazy);
    return std::make_unique<ReferenceEncoder>(adapter.config(), weights);
}

}  // namespace strix::vision

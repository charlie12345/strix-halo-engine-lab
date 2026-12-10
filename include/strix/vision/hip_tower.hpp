#pragma once
// The HIP device tower of a served family as a vision::DeviceTowerFactory (strix/vision/tower_backend.hpp). Include
// only from a binary that links strix_vision_encoder_hip: vision::Encoder is defined in that library.
//
// STRIX_VISION_RESIDENT (default 1): the FP16 panels are uploaded now and vision::prepare_backend moves the first
// image's first-use costs to start (projector panels, the workspace of the adapter's largest input up to
// kPrepareEncoderRows and, STRIX_VISION_WARMUP default 1, one grey image through the whole encode path, outside the
// embed cache). 0: the first image uploads the tower through TowerLazyLoad. The rows of a request are the same either
// way.
#include "strix/env_flags.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/tower_backend.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace strix::vision {

// Throws std::exception on any refusal (shape, device memory): the service then does not start.
inline std::unique_ptr<EncoderBackend> make_hip_tower(VisionAdapter& adapter, const EncoderWeights& weights,
                                                      TowerLazyLoad& lazy) {
    const EncoderConfig config = adapter.config();
    validate(config, weights);
    std::string why;
    if (!hip_supported(config, &why)) throw std::runtime_error("--vision: the tower is not supported on the device: " + why);
    auto encoder = std::make_unique<Encoder>(config, adapter.device_options());
    if (resident_from_env()) {
        encoder->load(weights);
        const bool warm_up = envcfg::flag("STRIX_VISION_WARMUP", true);
        const PrepareReport r = prepare_backend(adapter, *encoder, weights, warm_up);
        const std::string warm = warm_up ? std::to_string(r.warmup_rows) + " rows " + std::to_string(static_cast<long>(r.warmup_ms)) + " ms" : "off";
        std::fprintf(stderr, "vision: resident tower + %zu projector panels, workspace for %u rows, %.1f MiB on the device, %.1f MiB pinned staging (%.0f ms); warm-up %s\n",
                     r.linears, r.reserved_rows, static_cast<double>(encoder->device_bytes()) / 1048576.0,
                     static_cast<double>(encoder->pinned_host_bytes()) / 1048576.0, r.prepare_ms, warm.c_str());
    } else {
        // The owner of the returned backend keeps it alive while these hooks can run (TowerLazyLoad).
        Encoder* const runner = encoder.get();
        const EncoderWeights* const w = &weights;
        lazy.load = [runner, w] { runner->load(*w); };
        lazy.rollback = [runner] { runner->unload(); };
    }
    return encoder;
}

}  // namespace strix::vision

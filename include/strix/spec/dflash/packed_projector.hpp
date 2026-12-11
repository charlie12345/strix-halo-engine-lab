#pragma once
// Replacement images of the block drafter's projection matrices, owned outside the drafter: fc.weight and the seven
// linears of a layer (strix/spec/dflash/linears.hpp). A target adapter that returns one from draft_projector() has
// those matrices evaluated here; the resident drafter (src/spec/dflash/dflash_resident.hpp) then leaves their BF16
// source out of its resident plan and rounds the stored products to its row convention itself.
//
// The interface carries no device type, so the drafter does not depend on the unit that launches an image (a compiled
// launcher is bound by the entry point that owns it). A layer is held whole (all seven linears) or not at all.
// Calls enqueue on `stream` (a native device stream, nullptr: the default stream) and return without waiting.
// Host only. Home: shared (strix::spec::dflash).
#include "strix/spec/dflash/linears.hpp"

#include <span>
#include <string>
#include <string_view>

namespace strix::spec::dflash {

class PackedProjector {
public:
    struct LayerOutput {
        LayerLinear role;
        unsigned outputs;
        float* output;  // device FP32 [rows][outputs], the unrounded products
    };

    virtual ~PackedProjector() = default;
    // Checkpoint names of the matrices held here (the drafter does not upload them).
    [[nodiscard]] virtual std::span<const std::string> replaced() const noexcept = 0;
    // Versioned name of the images and their schedule rule, for records.
    [[nodiscard]] virtual std::string_view identity() const noexcept = 0;
    [[nodiscard]] virtual bool holds_layer(unsigned layer) const noexcept = 0;
    [[nodiscard]] virtual bool holds_fc() const noexcept = 0;
    // One input [rows][width] against linears of `layer` that take `width` columns.
    virtual void project_layer(unsigned layer, const float* input, unsigned width, unsigned rows,
                               std::span<const LayerOutput> outputs, void* stream) = 0;
    // fc.weight: [rows][width] -> [rows][outputs].
    virtual void project_fc(const float* input, unsigned width, unsigned rows, unsigned outputs, float* output,
                            void* stream) = 0;
};

}  // namespace strix::spec::dflash

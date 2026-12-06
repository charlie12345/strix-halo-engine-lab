#pragma once
// Host admission of the integer W4A4 expert images (strix/moe/grouped_iu4_g64_class.hpp: rot, h128 and plain forms): which
// layers of a manifest get an image, in which mode, under which recipe, and what it costs. Pure manifest inspection (no I/O); the resolver, its
// memory charge and the loader (HipModelResidency::prepare_moe_w4a4) read this one plan. The recipe is the model's W4A4
// policy ([moe.a4_policy], strix/lowprec/a4_policy.hpp) as the class takes it (grouped_iu4_g64_class.hpp recipe()).
#include "strix/moe/grouped_iu4_g64_class.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/model_manifest.hpp"

#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace strix::moe_w4a4 {

namespace i4 = moe_core::grouped_iu4_g64;

struct Layer {
    std::uint32_t gate = 0, up = 0, down = 0;  // manifest tensor indices
    unsigned hidden = 0, intermediate = 0, experts = 0;
    std::uint32_t layer = 0;                   // block index (blk.<N>.)
    i4::LayerMode mode = i4::LayerMode::none;
};
// What the user typed: the arm, an optional explicit form, and whether calibration moments were named
// (STRIX_MOE_W4A4_SMOOTH; a recipe with a smoothing fold needs them).
struct Request {
    i4::Arm arm = i4::Arm::p1;
    bool activation_given = false;
    i4::Activation activation = i4::Activation::h128;
    bool smooth_moments = false;
};
struct Plan {
    i4::Recipe recipe{};
    i4::Arm arm = i4::Arm::p1;
    float smooth_alpha = 0.5F;     // the policy's SmoothQuant exponent
    std::vector<Layer> layers;     // layers with an image (mode gate_up or full)
    std::uint32_t policy_layers = 0;  // layers of the class the policy keeps on their incumbent kernels
    std::uint64_t bytes = 0;       // device bytes of the images
    const char* refusal = nullptr; // why there is no layer (nullptr when layers is not empty)
};

// The W4A4 policy of a class geometry. The Qwen contracts are selected by width (one GGUF architecture name), so the
// geometry names the model: 2048 x 512 = qwen4-35b-a3b, 2560 x 640 = qwen3.8-flash-next.
[[nodiscard]] constexpr lowprec::a4::Policy policy(unsigned hidden, unsigned intermediate) noexcept {
    static_assert(std::size(i4::kGeometries) == 2U, "name the policy of every class geometry");
    (void)intermediate;
    return hidden == 2048U ? STRIX_A4_POLICY(model_data::qwen4_35b_a3b::moe) : STRIX_A4_POLICY(model_data::qwen3_8_flash_next::moe);
}
[[nodiscard]] inline int block_of(std::string_view name) {
    if (!name.starts_with("blk.")) return -1;
    int v = 0;
    std::size_t i = 4;
    for (; i < name.size() && name[i] >= '0' && name[i] <= '9' && i < 8U; ++i) v = v * 10 + (name[i] - '0');
    return i > 4U && i < name.size() && name[i] == '.' ? v : -1;
}

// Layers whose three routed-expert tensors are local, of a type the host dequantiser reads, shaped
// gate / up [hidden, intermediate, experts] and down [intermediate, hidden, experts] with a geometry of the class, in
// the mode the policy and the arm give them.
// every_layer: ignore the policy's layer modes (the calibration tap names every layer of the class geometry).
[[nodiscard]] inline Plan plan(const ModelManifest& manifest, const Request& request, bool every_layer = false) {
    constexpr std::string_view gate_name = ".ffn_gate_exps.weight";
    Plan out;
    out.arm = request.arm;
    const auto find = [&](const std::string& name) -> int {
        for (std::size_t i = 0; i < manifest.tensors.size(); ++i)
            if (manifest.tensors[i].name == name) return static_cast<int>(i);
        return -1;
    };
    const auto matrix = [](const ManifestTensor& t, std::uint64_t k, std::uint64_t n, std::uint64_t experts) {
        if (t.placement.kind != PlacementKind::local || t.dimensions.size() != 3U || t.dimensions[0] != k ||
            t.dimensions[1] != n || t.dimensions[2] != experts || !ggml_dequant::supported(t.ggml_type))
            return false;
        const auto g = ggml_dequant::geometry(t.ggml_type);
        return g && k % g->block_elements == 0U && t.byte_size == experts * n * (k / g->block_elements) * g->block_bytes;
    };
    bool any = false, recipe_set = false, smooth_missing = false;
    for (std::size_t i = 0; i < manifest.tensors.size(); ++i) {
        const auto& gate = manifest.tensors[i];
        if (!gate.name.ends_with(gate_name) || gate.dimensions.size() != 3U) continue;
        const std::string prefix = gate.name.substr(0, gate.name.size() - gate_name.size());
        const int up = find(prefix + ".ffn_up_exps.weight"), down = find(prefix + ".ffn_down_exps.weight"), block = block_of(gate.name);
        if (up < 0 || down < 0 || block < 0) continue;
        const std::uint64_t h = gate.dimensions[0], inter = gate.dimensions[1], experts = gate.dimensions[2];
        if (h > 65536U || inter > 65536U || experts == 0U || experts > 65536U ||
            !i4::supported(static_cast<unsigned>(h), static_cast<unsigned>(inter)))
            continue;
        if (!matrix(gate, h, inter, experts) || !matrix(manifest.tensors[static_cast<std::size_t>(up)], h, inter, experts) ||
            !matrix(manifest.tensors[static_cast<std::size_t>(down)], inter, h, experts))
            continue;
        any = true;
        const auto p = policy(static_cast<unsigned>(h), static_cast<unsigned>(inter));
        const auto r = i4::recipe(p, request.activation_given, request.activation, request.arm);
        if (!recipe_set) { out.recipe = r; out.smooth_alpha = p.smooth_alpha; recipe_set = true; }
        if (!r.ok || r.activation != out.recipe.activation || r.weight != out.recipe.weight) continue;
        if ((r.smooth_down || r.smooth_gate_up) && !request.smooth_moments) { smooth_missing = true; continue; }
        if (r.activation == i4::Activation::rot && !moe_core::grouped_iu4_g64::rot_shape(static_cast<unsigned>(h), static_cast<unsigned>(inter)))
            continue;
        const auto mode = every_layer ? i4::LayerMode::full : i4::layer_mode(p, static_cast<std::uint32_t>(block), request.arm);
        if (mode == i4::LayerMode::none) { ++out.policy_layers; continue; }
        out.layers.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(up), static_cast<std::uint32_t>(down),
                              static_cast<unsigned>(h), static_cast<unsigned>(inter), static_cast<unsigned>(experts),
                              static_cast<std::uint32_t>(block), mode});
        out.bytes += i4::layer_bytes(static_cast<unsigned>(h), static_cast<unsigned>(inter), static_cast<unsigned>(experts), mode,
                                     r.activation) + 3U * 256U + (r.smooth_gate_up ? h * 4U + 256U : 0U);
    }
    if (out.layers.empty())
        out.refusal = !any ? "no routed-expert layer of the class geometry" :
            !out.recipe.ok ? "the model's a4_policy is outside the class (rotation, group, weight rule or gate/up smoothing)" :
            smooth_missing ? "the recipe folds a calibrated smoothing: name the moments with STRIX_MOE_W4A4_SMOOTH" :
            "the policy keeps every layer at A8";
    return out;
}

}  // namespace strix::moe_w4a4

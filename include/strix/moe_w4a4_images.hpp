#pragma once
// Host admission of the integer W4A4 g64 expert images (moe_core/grouped_iu4_g64.hpp): which layers of a manifest get an
// image and what it costs. Pure manifest inspection (no I/O); the loader (HipModelResidency::prepare_moe_w4a4) and the
// resolver's memory charge read this one list.
#include "strix/moe/grouped_iu4_g64_class.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/model_manifest.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strix::moe_w4a4 {

struct Layer {
    std::uint32_t gate = 0, up = 0, down = 0;  // manifest tensor indices
    unsigned hidden = 0, intermediate = 0, experts = 0;
};

// Layers whose three routed-expert tensors are local, of a type the host dequantiser reads, shaped
// gate / up [hidden, intermediate, experts] and down [intermediate, hidden, experts] with a geometry of the class.
[[nodiscard]] inline std::vector<Layer> admitted_layers(const ModelManifest& manifest) {
    namespace i4 = moe_core::grouped_iu4_g64;
    constexpr std::string_view gate_name = ".ffn_gate_exps.weight";
    std::vector<Layer> layers;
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
    for (std::size_t i = 0; i < manifest.tensors.size(); ++i) {
        const auto& gate = manifest.tensors[i];
        if (!gate.name.ends_with(gate_name) || gate.dimensions.size() != 3U) continue;
        const std::string prefix = gate.name.substr(0, gate.name.size() - gate_name.size());
        const int up = find(prefix + ".ffn_up_exps.weight"), down = find(prefix + ".ffn_down_exps.weight");
        if (up < 0 || down < 0) continue;
        const std::uint64_t h = gate.dimensions[0], inter = gate.dimensions[1], experts = gate.dimensions[2];
        if (h > 65536U || inter > 65536U || experts == 0U || experts > 65536U ||
            !i4::supported(static_cast<unsigned>(h), static_cast<unsigned>(inter)))
            continue;
        if (!matrix(gate, h, inter, experts) || !matrix(manifest.tensors[static_cast<std::size_t>(up)], h, inter, experts) ||
            !matrix(manifest.tensors[static_cast<std::size_t>(down)], inter, h, experts))
            continue;
        layers.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(up), static_cast<std::uint32_t>(down),
                          static_cast<unsigned>(h), static_cast<unsigned>(inter), static_cast<unsigned>(experts)});
    }
    return layers;
}

// Device bytes of the images of every admitted layer.
[[nodiscard]] inline std::uint64_t image_bytes(const ModelManifest& manifest) {
    std::uint64_t bytes = 0;
    for (const auto& l : admitted_layers(manifest))
        bytes += moe_core::grouped_iu4_g64::layer_bytes(l.hidden, l.intermediate, l.experts) + 3U * 256U;
    return bytes;
}

}  // namespace strix::moe_w4a4

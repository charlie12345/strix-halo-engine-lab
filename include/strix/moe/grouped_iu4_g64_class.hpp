#pragma once
// Public constants of the integer W4A4 g64 grouped expert class (contract and arithmetic: src/moe_core/grouped_iu4_g64.hpp):
// identities, activation variants, the geometries its body is built for and the size of its weight images. SDK-free and
// free of core headers, so resolvers and manifest admission can read it.
#include "strix/lowprec/a4_policy.hpp"
#include "strix/moe/expert_gemm_override.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strix::moe_core::grouped_iu4_g64 {

using Activation = expert_gemm::W4a4Activation;
inline constexpr unsigned kGroup = 64U, kBlock = 128U;
using Arm = expert_gemm::W4a4Arm;
inline constexpr std::string_view kIdentityH128 = "grouped-iu4a4-g64-h128-v1", kIdentityPlain = "grouped-iu4a4-g64-plain-v1";
[[nodiscard]] constexpr std::string_view identity(Activation a) noexcept {
    return a == Activation::plain ? kIdentityPlain : kIdentityH128;
}
[[nodiscard]] constexpr std::string_view word(Activation a) noexcept { return a == Activation::plain ? "plain" : "h128"; }
[[nodiscard]] constexpr std::string_view word(Arm a) noexcept { return a == Arm::p2 ? "p2" : "p1"; }

// What the body takes from a model's W4A4 policy (strix/lowprec/a4_policy.hpp, moe-a4-policy-v1):
//   rotation  128 -> h128, 0 -> plain (one variant for both projections; an explicit STRIX_MOE_W4A4_ACT replaces it);
//             32 / 64 or projections that differ are outside the class;
//   weight    amax -> the fast full range rule, mse_clip -> the per-group clip search (core/iu4.hpp);
//   a8_layers per layer and projection, see layer_mode;
//   group     the body's activation and weight groups are 64 inputs whatever the policy asks (a policy group of 32
//             is NOT honoured: the tiled core stages two scale groups per 128-input stage). effective() says what runs;
//   smooth    calibrated smoothing is not implemented here: a policy that asks for it is outside the class.
struct Recipe {
    Activation activation{};
    lowprec::a4::WeightRule weight{};
    bool ok = false;           // the class can run this policy
    bool group_differs = false;  // the policy asks for another group than 64
};
[[nodiscard]] constexpr Recipe recipe(const lowprec::a4::Policy& policy, bool activation_given, Activation given) noexcept {
    Recipe r{};
    const auto& g = policy.gate_up;
    const auto& d = policy.down;
    r.weight = g.weight;
    r.activation = activation_given ? given : g.rotation == 0U ? Activation::plain : Activation::h128;
    r.group_differs = g.group != kGroup || d.group != kGroup;
    r.ok = g.weight == d.weight && g.smooth == lowprec::a4::Smooth::off && d.smooth == lowprec::a4::Smooth::off &&
           (activation_given || (g.rotation == d.rotation && (g.rotation == 0U || g.rotation == 128U)));
    return r;
}
// The projection policy that actually runs (identity word through lowprec::a4::identity).
[[nodiscard]] constexpr lowprec::a4::ProjectionPolicy effective(const Recipe& r) noexcept {
    return {static_cast<std::uint16_t>(r.activation == Activation::plain ? 0U : 128U), static_cast<std::uint16_t>(kGroup),
            r.weight, lowprec::a4::Smooth::off};
}
// none: the layer keeps its incumbent kernels; gate_up: gate / up at A4, down on the incumbent kernel; full: both at A4.
enum class LayerMode : std::uint8_t { none, gate_up, full };
[[nodiscard]] constexpr LayerMode layer_mode(const lowprec::a4::Policy& policy, std::uint32_t layer, Arm arm) noexcept {
    using lowprec::a4::ActClass;
    using lowprec::a4::Projection;
    if (policy.act_class(layer, Projection::gate_up) != ActClass::a4) return LayerMode::none;
    return arm == Arm::p1 && policy.act_class(layer, Projection::down) == ActClass::a4 ? LayerMode::full : LayerMode::gate_up;
}

// Geometries the HIP body is instantiated for (hidden, intermediate): a compile-time list because the chain binding
// carries both widths as constants. A model outside it keeps its incumbent kernels.
struct Geometry { unsigned hidden, intermediate; };
inline constexpr Geometry kGeometries[] = {{2048U, 512U}, {2560U, 640U}};
[[nodiscard]] constexpr bool supported(unsigned hidden, unsigned intermediate) noexcept {
    for (const auto g : kGeometries)
        if (g.hidden == hidden && g.intermediate == intermediate) return true;
    return false;
}
// Image of one matrix (K inputs, N outputs) of one expert: nibbles then, separately, FP16 scale bits [N][K / 64].
[[nodiscard]] constexpr std::size_t code_bytes(unsigned k, unsigned n) noexcept { return std::size_t{k} * n / 2U; }
[[nodiscard]] constexpr std::size_t scale_count(unsigned k, unsigned n) noexcept { return std::size_t{n} * (k / kGroup); }
[[nodiscard]] constexpr std::size_t matrix_bytes(unsigned k, unsigned n) noexcept {
    return code_bytes(k, n) + scale_count(k, n) * 2U;
}
// The matrices of a layer's experts: gate and up, plus down in LayerMode::full.
[[nodiscard]] constexpr std::uint64_t layer_bytes(unsigned hidden, unsigned intermediate, unsigned experts,
                                                  LayerMode mode = LayerMode::full) noexcept {
    return mode == LayerMode::none ? 0U : std::uint64_t{experts} * (2U * matrix_bytes(hidden, intermediate) +
        (mode == LayerMode::full ? matrix_bytes(intermediate, hidden) : 0U));
}

}  // namespace strix::moe_core::grouped_iu4_g64

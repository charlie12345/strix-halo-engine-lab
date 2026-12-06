#pragma once
// Public constants of the integer W4A4 g64 grouped expert class (contract and arithmetic: src/moe_core/grouped_iu4_g64.hpp):
// identities, activation variants, the geometries its body is built for and the size of its weight images. SDK-free and
// free of core headers, so resolvers and manifest admission can read it.
#include "strix/moe/expert_gemm_override.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strix::moe_core::grouped_iu4_g64 {

using Activation = expert_gemm::W4a4Activation;
inline constexpr unsigned kGroup = 64U, kBlock = 128U;
inline constexpr std::string_view kIdentityH32 = "grouped-iu4a4-g64-h32-v1", kIdentityPlain = "grouped-iu4a4-g64-plain-v1";
[[nodiscard]] constexpr std::string_view identity(Activation a) noexcept {
    return a == Activation::plain ? kIdentityPlain : kIdentityH32;
}
[[nodiscard]] constexpr std::string_view word(Activation a) noexcept { return a == Activation::plain ? "plain" : "h32"; }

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
// All three matrices of a layer's experts.
[[nodiscard]] constexpr std::uint64_t layer_bytes(unsigned hidden, unsigned intermediate, unsigned experts) noexcept {
    return std::uint64_t{experts} * (2U * matrix_bytes(hidden, intermediate) + matrix_bytes(intermediate, hidden));
}

}  // namespace strix::moe_core::grouped_iu4_g64

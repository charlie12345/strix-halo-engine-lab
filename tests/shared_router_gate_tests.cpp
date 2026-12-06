#include "moe_core/shared_router_gate.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::size_t width = 2048U, experts = 256U, lanes = 256U;
using strix::moe_core::SharedRouterGateLayout;

void require(bool ok) {
    if (!ok) throw std::runtime_error("shared router gate contract");
}

float widen(std::uint16_t x) {
    return std::bit_cast<float>(std::uint32_t{x} << 16U);
}

float serial_tree(const std::array<std::uint16_t, width>& x, const std::array<float, width>& gate) {
    std::array<float, lanes> partial{};
    for (std::size_t lane = 0; lane < lanes; ++lane)
        for (std::size_t f = lane; f < width; f += lanes)
            partial[lane] += widen(x[f]) * gate[f];
    for (std::size_t stride = lanes / 2; stride > 0; stride /= 2)
        for (std::size_t lane = 0; lane < stride; ++lane)
            partial[lane] += partial[lane + stride];
    return 1.0F / (1.0F + std::exp(-partial.front()));
}

float staged_tree(const std::array<std::uint16_t, width>& x, const std::byte* row) {
    std::array<float, lanes> partial{};
    for (std::size_t tile = 0; tile < width; tile += lanes) {
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            float weight;
            std::memcpy(&weight, row + (tile + lane) * sizeof(weight), sizeof(weight));
            partial[lane] += widen(x[tile + lane]) * weight;
        }
    }
    for (std::size_t leaves = lanes; leaves > 1; leaves /= 2)
        for (std::size_t i = 0; i < leaves / 2; ++i)
            partial[i] += partial[i + leaves / 2];
    return 1.0F / (1.0F + std::exp(-partial.front()));
}
}

int main() {
    require(SharedRouterGateLayout::make(0, experts, true).bytes == 0U);
    require(SharedRouterGateLayout::make(width, 0, false).bytes == 0U);
    require(SharedRouterGateLayout::make(UINT32_MAX, UINT32_MAX, false).bytes == 0U);
    require(SharedRouterGateLayout::make(3, 1, true).gate_offset == 8U);
    for (const bool bf16 : {false, true}) {
        const auto layout = SharedRouterGateLayout::make(width, experts, bf16);
        require(layout.gate_offset == width * experts * (bf16 ? 2U : 4U));
        require(layout.bytes == layout.gate_offset + width * sizeof(float));
        std::vector<std::byte> packed(static_cast<std::size_t>(layout.bytes), std::byte{0xa5});
        std::array<float, width> gate{};
        gate[0] = 0x1p24F;
        gate[1] = -0x1p24F;
        gate[lanes] = 1.0F;
        const auto mask = std::uint32_t{0xffff0000U};
        std::array<std::uint16_t, width> x{};
        x.fill(0x3f80U);
        std::memcpy(packed.data() + layout.gate_offset, gate.data(), sizeof(gate));
        const auto* row = packed.data() + layout.gate_offset;
        require(row[-1] == std::byte{0xa5});
        require(std::memcmp(row, gate.data(), sizeof(gate)) == 0);
        const auto separate = serial_tree(x, gate);
        require(std::bit_cast<std::uint32_t>(separate) == std::bit_cast<std::uint32_t>(staged_tree(x, row)));
        float sequential = 0.0F;
        for (std::size_t f = 0; f < width; ++f) sequential = std::fma(widen(x[f]), gate[f], sequential);
        require(separate != 1.0F / (1.0F + std::exp(-sequential)));
        for (std::uint32_t token = 0; token < 64U; ++token) {
            for (std::size_t f = 0; f < width; ++f) {
                const float v = static_cast<float>(static_cast<int>((f + token) % 97U) - 48) / 32.0F;
                x[f] = static_cast<std::uint16_t>((std::bit_cast<std::uint32_t>(v) & mask) >> 16U);
                gate[f] = std::sin(v + static_cast<float>(f % 9U)) / 4096.0F;
            }
            std::memcpy(packed.data() + layout.gate_offset, gate.data(), sizeof(gate));
            require(std::bit_cast<std::uint32_t>(serial_tree(x, gate)) ==
                std::bit_cast<std::uint32_t>(staged_tree(x, row)));
        }
    }
}

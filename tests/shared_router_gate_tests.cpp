#include "moe_core/shared_router_gate.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::size_t width = 2048U, lanes = 256U;
using strix::moe_core::SharedRouterGateIndex;
using strix::moe_core::SharedRouterGateLayout;

void require(bool ok) {
    if (!ok) throw std::runtime_error("shared router gate contract");
}

float widen(std::uint16_t x) {
    return std::bit_cast<float>(std::uint32_t{x} << 16U);
}

// Order of core/gemv_tree.inc with 256 lanes: strided lane sums, then the halving tree.
float tree_sum(const std::array<std::uint16_t, width>& x, const std::array<float, width>& gate) {
    std::array<float, lanes> partial{};
    for (std::size_t lane = 0; lane < lanes; ++lane)
        for (std::size_t f = lane; f < width; f += lanes)
            partial[lane] += widen(x[f]) * gate[f];
    for (std::size_t stride = lanes / 2; stride > 0; stride /= 2)
        for (std::size_t lane = 0; lane < stride; ++lane)
            partial[lane] += partial[lane + stride];
    return partial.front();
}

// Independent oracle: double accumulation in feature order plus the float
// error bound of the tree (width / lanes serial adds, log2(lanes) tree levels).
void require_near_oracle(const std::array<std::uint16_t, width>& x, const std::array<float, width>& gate) {
    double exact = 0.0, magnitude = 0.0;
    for (std::size_t f = 0; f < width; ++f) {
        const double term = static_cast<double>(widen(x[f])) * static_cast<double>(gate[f]);
        exact += term;
        magnitude += std::fabs(term);
    }
    constexpr double depth = static_cast<double>(width / lanes + 8U + 1U);
    const double bound = depth * 0x1p-24 * magnitude * 1.01;
    const float tree = tree_sum(x, gate);
    require(std::fabs(static_cast<double>(tree) - exact) <= bound);
    const double sigmoid = 1.0 / (1.0 + std::exp(-exact));
    const float gated = 1.0F / (1.0F + std::exp(-tree));
    require(std::fabs(static_cast<double>(gated) - sigmoid) <= 0.25 * bound + 4.0 * 0x1p-24);
}

void layout_contract() {
    require(SharedRouterGateLayout::make(0).bytes == 0U);
    require(SharedRouterGateLayout::make(std::uint64_t{UINT32_MAX} + 1U).bytes == 0U);
    require(SharedRouterGateLayout::make(3).bytes == 12U);
    // One F32 row per layer: 8 KiB at width 2048, not the router's 2 MiB (F32) or 1 MiB (BF16).
    require(SharedRouterGateLayout::make(width).bytes == width * sizeof(float));
    std::uint64_t reserve = 0;
    for (std::uint32_t layer = 0; layer < 48U; ++layer) reserve += SharedRouterGateLayout::make(width).bytes;
    require(reserve == 48U * 8192U);
}

struct Owner {
    std::vector<float> rows;
};

void index_contract() {
    constexpr std::uint32_t hidden = 2048U;
    SharedRouterGateIndex<Owner> index;
    const int routers[2]{};
    Owner first{std::vector<float>(hidden, 1.0F)}, second{std::vector<float>(hidden, 2.0F)};
    require(!index.find(&routers[0], hidden));
    require(!index.add(nullptr, {&first, first.rows.data(), hidden}));
    require(!index.add(&routers[0], {&first, nullptr, hidden}));
    require(index.add(&routers[0], {&first, first.rows.data(), hidden}));
    require(index.add(&routers[1], {&first, first.rows.data(), hidden}));
    require(!index.add(&routers[0], {&first, first.rows.data(), hidden}));
    // A second resident owner on the same router (reload before the first is released).
    require(index.add(&routers[0], {&second, second.rows.data(), hidden}));
    require(index.size() == 3U);
    require(index.find(&routers[0], hidden)->gate == second.rows.data());
    require(index.find(&routers[1], hidden)->owner == &first);
    require(!index.find(&routers[0], hidden / 2U));
    // Releasing the old owner leaves the new one answering.
    index.remove(&first);
    require(index.find(&routers[0], hidden)->owner == &second);
    require(!index.find(&routers[1], hidden));
    // Releasing the new owner first falls back to the still resident old one.
    require(index.add(&routers[0], {&first, first.rows.data(), hidden}));
    require(index.find(&routers[0], hidden)->owner == &first);
    index.remove(&first);
    require(index.find(&routers[0], hidden)->owner == &second);
    index.remove(&second);
    require(index.size() == 0U && !index.find(&routers[0], hidden));
}

void chain_contract() {
    std::array<std::uint16_t, width> x{};
    std::array<float, width> gate{};
    // Exact case: integer products, the tree and the oracle agree exactly.
    x.fill(0x3f80U);
    for (std::size_t f = 0; f < width; ++f) gate[f] = static_cast<float>(static_cast<int>(f % 7U) - 3);
    double exact = 0.0;
    for (std::size_t f = 0; f < width; ++f) exact += gate[f];
    require(static_cast<double>(tree_sum(x, gate)) == exact);
    // Order sensitive case: the tree is not the serial FMA chain of the router logits.
    gate.fill(0.0F);
    gate[0] = 0x1p24F;
    gate[1] = -0x1p24F;
    gate[lanes] = 1.0F;
    float sequential = 0.0F;
    for (std::size_t f = 0; f < width; ++f) sequential = std::fma(widen(x[f]), gate[f], sequential);
    require(tree_sum(x, gate) != sequential);
    constexpr auto mask = std::uint32_t{0xffff0000U};
    for (std::uint32_t token = 0; token < 64U; ++token) {
        for (std::size_t f = 0; f < width; ++f) {
            const float v = static_cast<float>(static_cast<int>((f * 13U + token) % 97U) - 48) / 32.0F;
            x[f] = static_cast<std::uint16_t>((std::bit_cast<std::uint32_t>(v) & mask) >> 16U);
            gate[f] = std::sin(v + static_cast<float>(f % 9U)) / 64.0F;
        }
        require_near_oracle(x, gate);
    }
}
}

int main() {
    layout_contract();
    index_contract();
    chain_contract();
}

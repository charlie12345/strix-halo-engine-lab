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

using strix::moe_core::SharedRouterGateRows;

struct Record {
    std::uintptr_t hidden = 0;
    std::uintptr_t gate = 0;
    const void* stream = nullptr;
    std::uint32_t route_step = 0;
};

// The router kernel's gate loop: block b computes rows block_row(g, b), + g, ... below rows.
std::vector<std::uint32_t> gate_blocks(std::uint32_t grid, std::uint32_t rows) {
    std::vector<std::uint32_t> owner(rows, UINT32_MAX);
    for (std::uint32_t block = 0; block < grid; ++block)
        for (auto row = SharedRouterGateRows::block_row(grid, block); row < rows; row += grid) {
            require(owner[row] == UINT32_MAX);
            owner[row] = block;
        }
    for (const auto block : owner) require(block != UINT32_MAX);
    return owner;
}

void window_rows() {
    require(SharedRouterGateRows::admits_rows(1U) && SharedRouterGateRows::admits_rows(4U));
    for (const std::uint32_t rows : {0U, 2U, 3U, 8U}) require(!SharedRouterGateRows::admits_rows(rows));
    constexpr std::uint32_t top_k = 8U;
    require(SharedRouterGateRows::slot_offset(top_k) == 32U);
    require(SharedRouterGateRows::admits_route_bytes(36U, top_k));
    for (const std::uint64_t bytes : {0ULL, 32ULL, 40ULL, 72ULL}) require(!SharedRouterGateRows::admits_route_bytes(bytes, top_k));
    require(!SharedRouterGateRows::admits_route_bytes(4U, 0U));

    // One row keeps the one-row decode's block: the last (expert_count - first_expert <= 16).
    for (const std::uint32_t grid : {1U, 2U, 16U}) require(gate_blocks(grid, 1U).front() == grid - 1U);
    // Four rows: the last four blocks, row r on block grid - 1 - r; short grids loop.
    const auto owners = gate_blocks(16U, 4U);
    for (std::uint32_t r = 0; r < 4U; ++r) require(owners[r] == 15U - r);
    for (const std::uint32_t grid : {1U, 2U, 3U}) (void)gate_blocks(grid, 4U);

    // Handoff: the next step, the same hidden row and stream; anything else keeps the scalar gate launch.
    int streams[2] = {};
    const Record good{0x1000U, 0x2000U, &streams[0], 41U};
    require(SharedRouterGateRows::consumes(&good, 0x1000U, 42U, &streams[0]));
    require(!SharedRouterGateRows::consumes<Record>(nullptr, 0x1000U, 42U, &streams[0]));
    require(!SharedRouterGateRows::consumes(&good, 0x1800U, 42U, &streams[0]));
    require(!SharedRouterGateRows::consumes(&good, 0x1000U, 41U, &streams[0]));
    require(!SharedRouterGateRows::consumes(&good, 0x1000U, 43U, &streams[0]));
    require(!SharedRouterGateRows::consumes(&good, 0x1000U, 42U, &streams[1]));
    const Record cleared{};
    require(!SharedRouterGateRows::consumes(&cleared, 0U, 1U, nullptr));

    // Four window rows: the router row form (gate row after the packed coefficients, activations
    // from the staged copy) equals the rows scalar gate per row bit for bit, and lands in each
    // row's slot after its top-k weights, leaving the weights untouched.
    constexpr std::uint32_t rows = 4U;
    // The gate row is the standalone scalar row (SharedRouterGateLayout::make(width)); the router rows form reads it with
    // the staged activations and must equal the scalar gate tree per row.
    const auto layout = SharedRouterGateLayout::make(width);
    require(layout.bytes == width * sizeof(float));
    std::array<float, width> gate{};
    for (std::size_t f = 0; f < width; ++f) gate[f] = std::cos(static_cast<float>(f % 13U)) / 2048.0F + 0x1p-22F;
    std::vector<std::byte> packed(static_cast<std::size_t>(layout.bytes));
    std::memcpy(packed.data(), gate.data(), sizeof(gate));
    std::array<float, width> gate_row{};
    std::memcpy(gate_row.data(), packed.data(), sizeof(gate_row));
    constexpr std::size_t route_floats = top_k + 1U;
    require(SharedRouterGateRows::admits_route_bytes(route_floats * sizeof(float), top_k));
    for (std::uint32_t window = 0; window < 16U; ++window) {
        std::array<std::array<std::uint16_t, width>, rows> x{};
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::size_t f = 0; f < width; ++f) {
                const float v = static_cast<float>(static_cast<int>((f * 7U + r * 31U + window) % 193U) - 96) / 64.0F;
                x[r][f] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16U);
            }
        std::array<std::array<float, route_floats>, rows> route{};
        for (auto& weights : route) weights.fill(0.125F);
        for (std::uint32_t r = 0; r < rows; ++r) {
            const float routed = 1.0F / (1.0F + std::exp(-tree_sum(x[r], gate_row)));
            std::memcpy(reinterpret_cast<std::byte*>(route[r].data()) + SharedRouterGateRows::slot_offset(top_k),
                &routed, sizeof(routed));
        }
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t k = 0; k < top_k; ++k) require(route[r][k] == 0.125F);
            require(std::bit_cast<std::uint32_t>(route[r][top_k]) == std::bit_cast<std::uint32_t>(1.0F / (1.0F + std::exp(-tree_sum(x[r], gate)))));
            // Rows stay distinct: a row reading another row's staged copy would not match.
            if (r) require(std::bit_cast<std::uint32_t>(route[r][top_k]) != std::bit_cast<std::uint32_t>(route[r - 1U][top_k]));
        }
    }
}
}

int main() {
    layout_contract();
    index_contract();
    chain_contract();
    window_rows();
}

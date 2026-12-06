#include "core/gemv_rows.hpp"
#include "core/q8_0_transpose.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using strix::core::gemv_rows::ShortQ8;
namespace q8 = strix::core::q8_0;
namespace bf16 = strix::numeric::bf16_bits;

using Row = std::array<float, 512>;
using Leaves = std::array<float, 256>;

// CPU oracle of the incumbent virtual-256 lane tree: reduce each leaf across
// lanes 16/8/4/2/1, then combine the eight leaves 4/2/1.
float reduce(Leaves leaves) {
    for (unsigned distance = 128U; distance != 0U; distance /= 2U)
        for (unsigned i = 0; i < distance; ++i) leaves[i] = leaves[i + distance] + leaves[i];
    return leaves[0];
}

float per_row(const std::uint8_t* weights, unsigned out, const Row& input, bool reverse = false) {
    Leaves leaves{};
    for (unsigned k = 0; k < input.size(); ++k) {
        const unsigned feature = reverse ? (k + 256U) % 512U : k;
        auto& acc = leaves[feature % 256U];
        acc = std::fma(input[feature], q8::value(weights, input.size(), out, feature), acc);
    }
    return reduce(leaves);
}

template <unsigned Rows>
unsigned verify(unsigned outputs, std::uint32_t seed) {
    static_assert(ShortQ8::row_count(Rows) && ShortQ8::width == 512U);
    const auto random = [&] { seed = seed * 1664525U + 1013904223U; return seed; };
    constexpr std::array<std::uint16_t, 9> scales{0, 0x8000, 1, 0x8001, 0x0400, 0x3021, 0x496b, 0xad93, 0x3587};
    std::vector<std::uint8_t> weights(outputs * q8::row_bytes(ShortQ8::width));
    for (std::size_t block = 0; block < weights.size(); block += q8::kBlockBytes) {
        const auto scale = scales[(block / q8::kBlockBytes) % scales.size()];
        weights[block] = static_cast<std::uint8_t>(scale & 0xffU);
        weights[block + 1U] = static_cast<std::uint8_t>(scale >> 8U);
        for (unsigned i = 0; i < q8::kBlock; ++i) weights[block + 2U + i] = static_cast<std::uint8_t>(random() >> 24U);
    }
    std::array<Row, Rows> input{};
    std::array<float, Rows> gate{};
    for (unsigned r = 0; r < Rows; ++r) {
        gate[r] = r == 1U ? -0.0F : (0.25F - static_cast<float>(r) * 0.125F);
        for (unsigned k = 0; k < input[r].size(); ++k) {
            const auto v = random();
            input[r][k] = std::bit_cast<float>((v & 0x80000000U) | (0x34000000U + (v & 0x07ffffffU)));
            if (k % 17U == 0U) input[r][k] = std::bit_cast<float>(v & 0x8007ffffU);
        }
    }

    unsigned wrong_order = 0;
    for (unsigned out = 0; out < outputs; ++out) {
        std::array<Leaves, Rows> partial{};
        unsigned decoded = 0;
        for (unsigned lane = 0; lane < ShortQ8::lanes; ++lane) {
            const unsigned base = lane * ShortQ8::leaves;
            float coefficient[ShortQ8::chunks][ShortQ8::leaves];
            for (unsigned chunk = 0; chunk < ShortQ8::chunks; ++chunk)
                for (unsigned leaf = 0; leaf < ShortQ8::leaves; ++leaf) {
                    coefficient[chunk][leaf] = q8::value(weights.data(), ShortQ8::width, out, base + chunk * ShortQ8::chunk + leaf);
                    ++decoded;
                }
            for (unsigned first = 0; first < Rows; first += ShortQ8::row_batch)
                for (unsigned r = first; r < Rows && r < first + ShortQ8::row_batch; ++r) {
                    float activation[ShortQ8::chunks][ShortQ8::leaves];
                    for (unsigned chunk = 0; chunk < ShortQ8::chunks; ++chunk)
                        for (unsigned leaf = 0; leaf < ShortQ8::leaves; ++leaf)
                            activation[chunk][leaf] = input[r][base + chunk * ShortQ8::chunk + leaf];
                    ShortQ8::accumulate(partial[r].data() + base, coefficient, activation,
                        [](float& acc, float c, float x) { acc = std::fma(x, c, acc); });
                }
        }
        if (decoded != ShortQ8::width) throw std::runtime_error("expected one weight sweep per output");
        for (unsigned r = 0; r < Rows; ++r) {
            const float expected = per_row(weights.data(), out, input[r]), actual = reduce(partial[r]);
            const auto bits = std::bit_cast<std::uint32_t>(expected);
            if (std::bit_cast<std::uint32_t>(actual) != bits ||
                bf16::float_to_bf16(gate[r] * actual) != bf16::float_to_bf16(gate[r] * expected))
                throw std::runtime_error("short Q8 rows differ from independent virtual-256 reference");
            if (std::bit_cast<std::uint32_t>(per_row(weights.data(), out, input[r], true)) != bits) ++wrong_order;
        }
    }
    return wrong_order;
}
} // namespace

int main() try {
    static_assert(!ShortQ8::row_count(0) && !ShortQ8::row_count(3) && !ShortQ8::row_count(16));
    unsigned wrong_order = 0;
    for (const auto outputs : {1U, 7U, 33U, 2048U}) {
        wrong_order += verify<1>(outputs, 17U);
        wrong_order += verify<2>(outputs, 79U);
        wrong_order += verify<4>(outputs, 97U);
        wrong_order += verify<8>(outputs, 137U);
    }
    if (!wrong_order) throw std::runtime_error("reversed K chunks did not change any FP32 bits");
    std::cout << "Short Q8 R1/R2/R4/R8: FP32 and gated BF16 match bitwise; reversed chunks change "
              << wrong_order << " FP32 outputs\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

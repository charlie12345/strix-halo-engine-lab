// H32 IQ4_NL host encoder (strix/moe/h32.hpp encode_block) and the load-time image of a stored matrix
// (strix/moe/h32_repack.hpp): bytes equal to the converter's rule (tools/weight/ggml_ref_quant.py quant_h32_iq4_nl,
// numba and numpy forms agree on these blocks), reconstruction error bound, and the row repack of a stored Q8_0 matrix.
#include "strix/iq4_nl.hpp"
#include "strix/moe/h32_repack.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
namespace h32 = strix::moe_core::h32;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; }
}
// The generator of the reference script: x = ((lcg >> 8) % 2001 - 1000) / scale.
void lcg_block(unsigned seed, float scale, float (&x)[32]) {
    unsigned s = seed;
    for (auto& v : x) {
        s = (s * 1103515245U + 12345U) & 0x7fffffffU;
        v = static_cast<float>(static_cast<int>((s >> 8U) % 2001U) - 1000) / scale;
    }
}
// quant_h32_iq4_nl of the eight reference blocks (seeds 1-4 / 256; seed 9 / 4096 with x[5] = 3.75; zeros; 1e-20; 0.5).
constexpr std::uint8_t expected[8][18] = {
    {0x2d,0xa9,0xdd,0xbb,0xa4,0x25,0x2d,0x78,0x9d,0x19,0x2e,0x35,0xd1,0x50,0x17,0xcc,0x2c,0xc5},
    {0x11,0xa8,0x78,0x00,0x6c,0xff,0x28,0x45,0x4c,0xc5,0x80,0x1d,0x27,0xf7,0x47,0xfa,0x29,0x67},
    {0x32,0x2a,0xa7,0x7b,0x67,0xc3,0xcc,0xcb,0x74,0x4a,0x56,0xa4,0x77,0x6d,0xd7,0x58,0xc9,0x08},
    {0x2b,0xaa,0x37,0x43,0xcb,0x8c,0x79,0x55,0xc2,0x92,0xb8,0x9b,0x8b,0xd9,0x2c,0xe8,0xcd,0x80},
    {0x2e,0x20,0x22,0xde,0x23,0xef,0xed,0x11,0xdd,0x32,0x33,0xee,0x32,0xdd,0xee,0x41,0xfe,0x13},
    {0x00,0x00,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88},
    {0x00,0x00,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88,0x88},
    {0x37,0xa0,0xe8,0xb4,0x88,0x00,0x4b,0xe8,0xbb,0x2e,0xb4,0x8e,0xbb,0x2e,0x8e,0x4b,0x88,0xbb},
};
void reference_block(unsigned i, float (&x)[32]) {
    if (i < 4U) lcg_block(i + 1U, 256.0F, x);
    else if (i == 4U) { lcg_block(9U, 4096.0F, x); x[5] = 3.75F; }
    else for (auto& v : x) v = i == 5U ? 0.0F : i == 6U ? 1e-20F : 0.5F;
}
// Decoded block mapped back to input coordinates (converter dequant_h32_iq4_nl: IQ4_NL, butterfly, norm, then signs).
void decode_block(const std::uint8_t (&b)[18], float (&x)[32]) {
    std::uint16_t bits = static_cast<std::uint16_t>(b[0] | (b[1] << 8U));
    const float d = strix::iq4_nl::fp16_bits_to_float(bits);
    for (unsigned j = 0; j < 16U; ++j) {
        x[j] = d * h32::iq4_nl_values[b[2U + j] & 15U];
        x[16U + j] = d * h32::iq4_nl_values[b[2U + j] >> 4U];
    }
    for (unsigned stride = 1U; stride < 32U; stride *= 2U)
        for (unsigned j = 0; j < 32U; ++j) {
            if (j & stride) continue;
            const float lo = x[j], hi = x[j + stride];
            x[j] = lo + hi;
            x[j + stride] = lo - hi;
        }
    for (unsigned j = 0; j < 32U; ++j) x[j] = h32::sign(x[j] * h32::norm, j);
}
}  // namespace

int main() {
    for (unsigned i = 0; i < 8U; ++i) {
        float x[32];
        reference_block(i, x);
        std::uint8_t out[18];
        h32::encode_block(x, out);
        char what[64];
        std::snprintf(what, sizeof what, "block %u bytes equal the converter rule", i);
        check(std::memcmp(out, expected[i], 18U) == 0, what);
        if (i < 5U) {
            float y[32];
            decode_block(out, y);
            double err = 0.0, ref = 0.0;
            for (unsigned j = 0; j < 32U; ++j) { err += (y[j] - x[j]) * (y[j] - x[j]); ref += x[j] * x[j]; }
            std::snprintf(what, sizeof what, "block %u relative RMS error < 0.2", i);
            check(std::sqrt(err / ref) < 0.2, what);
        }
    }
    // A stored Q8_0 matrix (2 rows x 64): the image is encode_block of the format's dequantized values, row by row.
    constexpr std::size_t rows = 2U, k = 64U;
    std::vector<std::byte> q8(rows * (k / 32U) * 34U);
    std::vector<float> values(rows * k);
    for (std::size_t b = 0; b < rows * k / 32U; ++b) {
        std::byte* block = q8.data() + b * 34U;
        block[0] = std::byte{0x00};
        block[1] = std::byte{0x28};  // FP16 0x2800 = 1/32
        for (unsigned j = 0; j < 32U; ++j) {
            const int q = static_cast<int>((b * 7U + j * 13U) % 255U) - 127;
            block[2U + j] = static_cast<std::byte>(static_cast<std::int8_t>(q));
            values[b * 32U + j] = static_cast<float>(q) / 32.0F;
        }
    }
    std::vector<std::uint8_t> image(rows * h32::image_row_bytes(k));
    h32::repack_rows(8U, q8, rows, k, image);
    bool same = true;
    for (std::size_t b = 0; b < rows * k / 32U; ++b) {
        float x[32];
        for (unsigned j = 0; j < 32U; ++j) x[j] = values[b * 32U + j];
        std::uint8_t out[18];
        h32::encode_block(x, out);
        same = same && std::memcmp(out, image.data() + b * 18U, 18U) == 0;
    }
    check(same, "Q8_0 matrix image = encode_block of its dequantized rows");
    bool threw = false;
    try { h32::repack_rows(8U, q8, rows, 48U, image); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a width not a multiple of 32 is refused");
    if (failures) return 1;
    std::puts("h32 encode host test: ok");
    return 0;
}

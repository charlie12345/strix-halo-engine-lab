// Device parity fixture of rot-lut4-g32-v1 (core/lowprec_hip/rot_lut4_g32_kernels.hpp), no model:
//   input pack     device A8 codes / scales and FP16 rows == the host reference, bit for bit;
//   integer        rows_valu (M = 1 .. 4) == tile_iu8 (M = 5 .. 64) == the host reference, bit for bit, for every
//                  input row against every output of >= 1000 random tiles per width;
//   FP16           tile_f16 within a bound of the double reference of the same FP16 operands.
#include "core/iu4r.hpp"
#include "core/lowprec_hip/rot_lut4_g32_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace rl = strix::weight::rot_lut;
namespace k4 = strix::core::rot_lut4;
namespace a8 = strix::core::iu4r_a8;

bool ok(hipError_t status, const char* what) {
    if (status == hipSuccess) return true;
    std::printf("FAIL %s: %s\n", what, hipGetErrorString(status));
    return false;
}

// A host vector mirrored on the device.
template <class T>
struct Mirror {
    std::vector<T> host;
    T* device = nullptr;
    explicit Mirror(std::size_t n) : host(n) {}
    Mirror(const Mirror&) = delete;
    Mirror& operator=(const Mirror&) = delete;
    ~Mirror() {
        if (device) (void)hipFree(device);
    }
    bool up() {
        if (!device && !ok(hipMalloc(&device, host.size() * sizeof(T)), "hipMalloc")) return false;
        return ok(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    bool down() { return ok(hipMemcpy(host.data(), device, host.size() * sizeof(T), hipMemcpyDeviceToHost), "download"); }
};

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

bool run(unsigned width, unsigned outputs, const rl::Lut4Header& header, std::mt19937& rng) {
    constexpr unsigned kInputs = 64U;
    const unsigned blocks = width / rl::kTile;
    // Random tiles: every code and tier pattern is admissible, so the bytes are drawn directly.
    rl::Lut4Image image(header, outputs, width);
    std::uniform_real_distribution<float> scale(0.5e-3F, 4.0e-3F);
    for (auto& b : image.tiles) b = static_cast<std::uint8_t>(rng());
    for (auto& s : image.row_scale) s = scale(rng);
    std::normal_distribution<float> nd(0.0F, 1.25F);
    Mirror<float> input(std::size_t{kInputs} * width);
    for (auto& v : input.host) v = nd(rng);
    for (unsigned j = 0; j < rl::kTile; ++j) input.host[std::size_t{7U} * width + j] = 0.0F;  // an all-zero block
    std::vector<float> rotated = input.host;
    strix::core::iu4r::rotate_rows(rotated.data(), kInputs, width);
    const auto reference_pack = rl::pack_activations(rotated.data(), kInputs, width);
    const auto reference_f16 = rl::pack_activations_fp16(rotated.data(), kInputs, width);
    const auto lut = rl::fp16_lut(header);

    Mirror<std::uint8_t> tiles(image.tiles.size());
    Mirror<float> row_scale(outputs), scales(std::size_t{kInputs} * blocks);
    Mirror<a8::ActivationWords> codes(std::size_t{kInputs} * (width / 8U));
    Mirror<std::uint16_t> input16(std::size_t{kInputs} * width), lut16(lut.size());
    Mirror<float> out_tile(std::size_t{kInputs} * outputs), out_rows(std::size_t{kInputs} * outputs), out_f16(std::size_t{kInputs} * outputs);
    tiles.host = image.tiles;
    row_scale.host = image.row_scale;
    lut16.host.assign(lut.begin(), lut.end());
    if (!input.up() || !tiles.up() || !row_scale.up() || !scales.up() || !codes.up() || !input16.up() || !lut16.up() ||
        !out_tile.up() || !out_rows.up() || !out_f16.up())
        return false;

    // Input packs.
    if (!ok(k4::launch_pack_a8({input.device, codes.device, scales.device, kInputs, width}, nullptr), "pack_a8") ||
        !ok(k4::launch_pack_f16({input.device, input16.device, kInputs, width}, nullptr), "pack_f16") ||
        !ok(hipDeviceSynchronize(), "sync") || !codes.down() || !scales.down() || !input16.down())
        return false;
    bool pack = true;
    for (std::size_t m = 0; pack && m < kInputs; ++m) {
        for (std::size_t b = 0; pack && b < blocks; ++b)
            pack = same_bits(scales.host[m * blocks + b], reference_pack.scales[m * blocks + b]);
        for (std::size_t j = 0; pack && j < width; ++j) {
            const auto words = codes.host[m * (width / 8U) + j / 8U];
            const auto byte = static_cast<std::int8_t>((j % 2U ? words.odd : words.even) >> (8U * ((j % 8U) / 2U)));
            pack = byte == reference_pack.codes[m * width + j];
        }
    }
    const bool pack16 = input16.host == reference_f16;
    if (!pack) std::printf("FAIL A8 input pack differs from the host reference (K=%u)\n", width);
    if (!pack16) std::printf("FAIL FP16 input pack differs from the host reference (K=%u)\n", width);

    // Tensor schedule at M = 64, and at ragged row counts.
    k4::IntegerArgs integer{tiles.device, row_scale.device, rl::lut4_table(header), codes.device, scales.device,
                            out_tile.device, outputs, kInputs, width};
    if (!ok(k4::launch_integer(integer, nullptr), "tile_iu8 M=64") || !ok(hipDeviceSynchronize(), "sync") || !out_tile.down())
        return false;
    bool host_equal = true;
    for (std::size_t m = 0; host_equal && m < kInputs; ++m)
        for (std::size_t n = 0; host_equal && n < outputs; ++n)
            host_equal = same_bits(out_tile.host[m * outputs + n], rl::reference_dot_lanes(image, n, reference_pack, m));
    if (!host_equal) std::printf("FAIL tile_iu8 M=64 differs from the host reference (K=%u)\n", width);
    bool ragged = true;
    for (const unsigned inputs : {5U, 17U, 33U}) {
        auto p = integer;
        p.inputs = inputs;
        p.out = out_rows.device;
        if (!ok(k4::launch_integer(p, nullptr), "tile_iu8 ragged") || !ok(hipDeviceSynchronize(), "sync") || !out_rows.down()) return false;
        ragged = ragged && std::memcmp(out_rows.host.data(), out_tile.host.data(), std::size_t{inputs} * outputs * sizeof(float)) == 0;
    }
    if (!ragged) std::printf("FAIL tile_iu8 depends on the row count (K=%u)\n", width);

    // Lane schedule: M = 1 for every input row, then M = 2, 3, 4 on consecutive rows; each against the tensor result.
    bool lanes = true;
    for (unsigned rows = 1U; rows <= k4::kMaxRowsValu; ++rows)
        for (unsigned first = 0; first + rows <= kInputs; first += rows) {
            auto p = integer;
            p.inputs = rows;
            p.codes = codes.device + std::size_t{first} * (width / 8U);
            p.scales = scales.device + std::size_t{first} * blocks;
            p.out = out_rows.device + std::size_t{first} * outputs;
            if (!ok(k4::launch_integer(p, nullptr), "rows_valu")) return false;
            if (first + 2U * rows > kInputs) {
                if (!ok(hipDeviceSynchronize(), "sync") || !out_rows.down()) return false;
                const std::size_t count = std::size_t{first + rows} * outputs;
                const bool equal = std::memcmp(out_rows.host.data(), out_tile.host.data(), count * sizeof(float)) == 0;
                if (!equal) std::printf("FAIL rows_valu<%u> != tile_iu8 (K=%u)\n", rows, width);
                lanes = lanes && equal;
            }
        }

    // FP16 evaluation against the double reference of the same operands.
    if (!ok(k4::launch_tile_f16({tiles.device, row_scale.device, lut16.device, input16.device, out_f16.device, outputs, kInputs, width}, nullptr),
            "tile_f16") ||
        !ok(hipDeviceSynchronize(), "sync") || !out_f16.down())
        return false;
    bool f16 = true;
    double worst = 0.0;
    for (std::size_t m = 0; m < kInputs; ++m)
        for (std::size_t n = 0; n < outputs; ++n) {
            double magnitude = 0.0;
            for (std::size_t j = 0; j < width; ++j)
                magnitude += std::fabs(static_cast<double>(strix::weight::ieee_half::decode(lut[(image.tier(n, j) << 4U) | image.code(n, j)])) *
                                       static_cast<double>(strix::weight::ieee_half::decode(reference_f16[m * width + j])));
            magnitude *= static_cast<double>(image.row_scale[n]);
            const double reference = rl::reference_dot_fp16(image, n, reference_f16.data() + m * width);
            const double error = std::fabs(static_cast<double>(out_f16.host[m * outputs + n]) - reference) / (magnitude + 1e-30);
            worst = std::max(worst, error);
            // Exact FP16 products summed in FP32 in any order, then one scale product: (K + 4) 2^-24 of the absolute sum.
            f16 = f16 && error <= static_cast<double>(width + 4U) * 0x1p-24;
        }
    if (!f16) std::printf("FAIL tile_f16 beyond the FP32 summation bound (K=%u, worst %.3g)\n", width, worst);

    const bool all = pack && pack16 && host_equal && ragged && lanes && f16;
    std::printf("%s rot-lut4-g32 K=%u outputs=%u tiles=%u inputs=%u: pack=bitwise M1..4==M5..64==host bitwise, f16 worst %.3g of |sum|\n",
                all ? "PASS" : "FAIL", width, outputs, outputs * blocks, kInputs, worst);
    return all;
}

}  // namespace

int main() {
    std::mt19937 rng(20261209U);
    rl::Lut4Header fitted;
    fitted.table = {6, 19, 32, 46, 60, 77, 98, 127};
    bool all = true;
    all = run(2048U, 125U, rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table}, rng) && all;  // 1000 tiles
    all = run(512U, 501U, fitted, rng) && all;                                                 // 1002 tiles
    all = run(256U, 19U, fitted, rng) && all;                                                  // one tile per row, ragged N
    return all ? 0 : 1;
}

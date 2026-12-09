// Device parity fixture of rot-lut4-g32-v1 and rot-lut6-g32-v1 (core/lowprec_hip/rot_lut4_g32_kernels.hpp), no model:
//   byte select    the device instruction == the contract's selector rule for every selector 0 .. 15 (the 16-entry
//                  codebook decode stands on selectors 8 .. 15);
//   input pack     device A8 codes / scales and FP16 rows == the host reference, bit for bit;
//   integer        rows_valu (M = 1 .. 4) == tile_iu8 (M = 5 .. 64) == the host reference, bit for bit, for every
//                  input row against every output of >= 1000 random tiles per width, both bit widths;
//   FP16           tile_f16 with 1, 2, 4 and 8 waves == the one-wave reference kernel below, bit for bit, and that
//                  result within a bound of the double reference of the same FP16 operands.
#include "core/iu4r.hpp"
#include "core/lowprec_hip/rot_lut4_g32_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace rl = strix::weight::rot_lut;
namespace kr = strix::core::rot_lut_g32;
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

// ---------------------------------------------------------------------------------------------------------------------
// Byte-select probe: 4 source pairs x 32 selector words. Lanes 0 .. 15 use one selector in all four bytes, lanes
// 16 .. 31 four different ones.
struct ProbeArgs {
    std::uint32_t hi[4], lo[4];
    std::uint32_t* out;  // 4 x 32
};
constexpr std::uint32_t probe_selector(unsigned lane) {
    const unsigned s = lane % 16U;
    return lane < 16U ? s * 0x01010101U : s | (((s + 5U) % 16U) << 8U) | (((s + 10U) % 16U) << 16U) | (((s + 15U) % 16U) << 24U);
}
__global__ __launch_bounds__(32) void probe_byte_select(ProbeArgs p) {
    p.out[blockIdx.x * 32U + threadIdx.x] = rl::byte_select(p.hi[blockIdx.x], p.lo[blockIdx.x], probe_selector(threadIdx.x));
}
bool probe() {
    // Bytes 1, 3, 5, 7 negative in every one of the patterns 0101, 1010, 0000 and 1111 (byte 1 first).
    ProbeArgs p{{0x8877e655U, 0x0877e655U, 0x0877665fU, 0x88f7e6d5U}, {0x44b3a211U, 0xc4b32211U, 0x44b32211U, 0xc4b3a291U}, nullptr};
    Mirror<std::uint32_t> out(128U);
    if (!out.up()) return false;
    p.out = out.device;
    STRIX_HIP_LAUNCH_GGL(Wave32, probe_byte_select, dim3(4U), dim3(32U), 0U, nullptr, p);
    if (!ok(hipGetLastError(), "probe_byte_select") || !ok(hipDeviceSynchronize(), "sync") || !out.down()) return false;
    bool all = true;
    for (unsigned source = 0; source < 4U; ++source)
        for (unsigned lane = 0; lane < 32U; ++lane) {
            const std::uint32_t expected = rl::byte_select_model(p.hi[source], p.lo[source], probe_selector(lane));
            if (out.host[source * 32U + lane] == expected) continue;
            std::printf("FAIL byte select: source %08x:%08x selector %08x gave %08x, the contract says %08x\n", p.hi[source],
                        p.lo[source], probe_selector(lane), out.host[source * 32U + lane], expected);
            all = false;
        }
    std::printf("%s byte select == contract rule for selectors 0..15 (4 sources x 32 selector words)\n", all ? "PASS" : "FAIL");
    return all;
}

// ---------------------------------------------------------------------------------------------------------------------
// The FP16 evaluation as one wave per 16 x 16 output tile, every lane reading its own 16 table entries per K16 step:
// the plain statement of acc = wmma(a, b, acc) in ascending K that tile_f16 must reproduce for any number of waves.
template <unsigned Bits>
__global__ __launch_bounds__(32) void reference_tile_f16(kr::F16Args p) {
    using S = rl::Storage<Bits>;
    __shared__ std::uint16_t lut[rl::kTiers << Bits];
    const unsigned lane = threadIdx.x, lane_column = lane % 16U, lane_row = lane / 16U;
#pragma unroll
    for (unsigned i = 0; i < (rl::kTiers << Bits) / 32U; ++i) lut[i * 32U + lane] = p.lut[i * 32U + lane];
    __syncthreads();
    const unsigned output = blockIdx.x * 16U + lane_column, input = blockIdx.y * 16U + lane_column;
    const unsigned first_input = blockIdx.y * 16U + lane_row;
    const bool has_output = output < p.outputs, has_input = input < p.inputs;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(has_output ? output : 0U) * S::row_bytes(p.width);
    const std::uint16_t* x = p.input + static_cast<std::size_t>(has_input ? input : 0U) * p.width;
    kr::Float8 acc{};
    for (unsigned k16 = 0; k16 < p.width / 16U; ++k16) {
        const kr::Bits16x16 b = kr::f16_fragment<Bits>(row + static_cast<std::size_t>(k16 / 16U) * S::tile_bytes, k16 % 16U, lut);
        kr::Bits16x16 a;
        __builtin_memcpy(&a, x + static_cast<std::size_t>(k16) * 16U, sizeof(a));
        acc = STRIX_HIP_WMMA_F16(__builtin_bit_cast(kr::Half16, a), __builtin_bit_cast(kr::Half16, b), acc);
    }
    if (!has_output) return;
    const float row_scale = p.row_scale[output];
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) {
        const unsigned m = first_input + 2U * e;
        if (m < p.inputs) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[e] * row_scale;
    }
}

template <unsigned Bits>
bool run(unsigned width, unsigned outputs, const rl::Header<Bits>& header, std::mt19937& rng) {
    constexpr unsigned kInputs = 128U, kIntegerInputs = kr::kMaxRowsInteger;
    const unsigned blocks = width / rl::kTile;
    // Random tiles: every code and tier pattern is admissible, so the bytes are drawn directly.
    rl::Image<Bits> image(header, outputs, width);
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
    Mirror<float> out_tile(std::size_t{kInputs} * outputs), out_rows(std::size_t{kInputs} * outputs);
    Mirror<float> out_f16(std::size_t{kInputs} * outputs), out_waves(std::size_t{kInputs} * outputs);
    tiles.host = image.tiles;
    row_scale.host = image.row_scale;
    lut16.host.assign(lut.begin(), lut.end());
    if (!input.up() || !tiles.up() || !row_scale.up() || !scales.up() || !codes.up() || !input16.up() || !lut16.up() ||
        !out_tile.up() || !out_rows.up() || !out_f16.up() || !out_waves.up())
        return false;

    // Input packs.
    if (!ok(kr::launch_pack_a8({input.device, codes.device, scales.device, kInputs, width}, nullptr), "pack_a8") ||
        !ok(kr::launch_pack_f16({input.device, input16.device, kInputs, width}, nullptr), "pack_f16") ||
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

    // Tensor schedule at M = 64 against the level-table reference, and at ragged row counts.
    kr::IntegerArgs<Bits> integer{tiles.device, row_scale.device, rl::device_table(header), codes.device, scales.device,
                                  out_tile.device, outputs, kIntegerInputs, width};
    if (!ok(kr::launch_integer(integer, nullptr), "tile_iu8 M=64") || !ok(hipDeviceSynchronize(), "sync") || !out_tile.down())
        return false;
    bool host_equal = true;
    for (std::size_t m0 = 0; host_equal && m0 < kIntegerInputs; m0 += 16U)
        for (std::size_t n0 = 0; host_equal && n0 < outputs; n0 += 16U) {
            float reference[256];
            rl::reference_tile16(image, n0, reference_pack, m0, reference);
            for (std::size_t m = m0; host_equal && m < m0 + 16U; ++m)
                for (std::size_t n = n0; host_equal && n < std::min<std::size_t>(outputs, n0 + 16U); ++n)
                    host_equal = same_bits(out_tile.host[m * outputs + n], reference[(m - m0) * 16U + (n - n0)]);
        }
    if (!host_equal) std::printf("FAIL tile_iu8 M=64 differs from the host reference (lut%u K=%u)\n", Bits, width);
    bool ragged = true;
    for (const unsigned inputs : {5U, 17U, 33U}) {
        auto p = integer;
        p.inputs = inputs;
        p.out = out_rows.device;
        if (!ok(kr::launch_integer(p, nullptr), "tile_iu8 ragged") || !ok(hipDeviceSynchronize(), "sync") || !out_rows.down()) return false;
        ragged = ragged && std::memcmp(out_rows.host.data(), out_tile.host.data(), std::size_t{inputs} * outputs * sizeof(float)) == 0;
    }
    if (!ragged) std::printf("FAIL tile_iu8 depends on the row count (lut%u K=%u)\n", Bits, width);

    // Lane schedule: M = 1 for every input row, then M = 2, 3, 4 on consecutive rows; each against the tensor result.
    bool lanes = true;
    for (unsigned rows = 1U; rows <= kr::kMaxRowsValu; ++rows)
        for (unsigned first = 0; first + rows <= kIntegerInputs; first += rows) {
            auto p = integer;
            p.inputs = rows;
            p.codes = codes.device + std::size_t{first} * (width / 8U);
            p.scales = scales.device + std::size_t{first} * blocks;
            p.out = out_rows.device + std::size_t{first} * outputs;
            if (!ok(kr::launch_integer(p, nullptr), "rows_valu")) return false;
            if (first + 2U * rows > kIntegerInputs) {
                if (!ok(hipDeviceSynchronize(), "sync") || !out_rows.down()) return false;
                const std::size_t count = std::size_t{first + rows} * outputs;
                const bool equal = std::memcmp(out_rows.host.data(), out_tile.host.data(), count * sizeof(float)) == 0;
                if (!equal) std::printf("FAIL rows_valu<%u> != tile_iu8 (lut%u K=%u)\n", rows, Bits, width);
                lanes = lanes && equal;
            }
        }

    // FP16 evaluation: the one-wave reference kernel against the double reference of the same operands ...
    const kr::F16Args f16_args{tiles.device, row_scale.device, lut16.device, input16.device, out_f16.device, outputs, kInputs, width};
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, reference_tile_f16<Bits>, dim3((outputs + 15U) / 16U, (kInputs + 15U) / 16U), dim3(32U), 0U,
                         nullptr, f16_args);
    if (!ok(hipGetLastError(), "reference_tile_f16") || !ok(hipDeviceSynchronize(), "sync") || !out_f16.down()) return false;
    bool f16 = true;
    double worst = 0.0;
    for (std::size_t m = 0; m < kInputs; ++m)
        for (std::size_t n = 0; n < outputs; ++n) {
            double magnitude = 0.0;
            for (std::size_t j = 0; j < width; ++j)
                magnitude += std::fabs(static_cast<double>(strix::weight::ieee_half::decode(lut[(image.tier(n, j) << Bits) | image.code(n, j)])) *
                                       static_cast<double>(strix::weight::ieee_half::decode(reference_f16[m * width + j])));
            magnitude *= static_cast<double>(image.row_scale[n]);
            const double reference = rl::reference_dot_fp16(image, n, reference_f16.data() + m * width);
            const double error = std::fabs(static_cast<double>(out_f16.host[m * outputs + n]) - reference) / (magnitude + 1e-30);
            worst = std::max(worst, error);
            // Exact FP16 products summed in FP32 in any order, then one scale product: (K + 4) 2^-24 of the absolute sum.
            f16 = f16 && error <= static_cast<double>(width + 4U) * 0x1p-24;
        }
    if (!f16) std::printf("FAIL reference_tile_f16 beyond the FP32 summation bound (lut%u K=%u, worst %.3g)\n", Bits, width, worst);
    // ... and tile_f16 against it, bit for bit: every wave count on all rows, the automatic choice on ragged row counts.
    bool waves_equal = true;
    const auto compare_waves = [&](unsigned inputs, unsigned waves) {
        auto p = f16_args;
        p.inputs = inputs;
        p.out = out_waves.device;
        std::fill(out_waves.host.begin(), out_waves.host.end(), -1.0F);
        if (!out_waves.up() || !ok(kr::launch_tile_f16<Bits>(p, nullptr, waves), "tile_f16") || !ok(hipDeviceSynchronize(), "sync") ||
            !out_waves.down())
            return false;
        bool equal = std::memcmp(out_waves.host.data(), out_f16.host.data(), std::size_t{inputs} * outputs * sizeof(float)) == 0;
        for (std::size_t i = std::size_t{inputs} * outputs; equal && i < out_waves.host.size(); ++i) equal = out_waves.host[i] == -1.0F;
        if (!equal) std::printf("FAIL tile_f16 waves=%u inputs=%u != one-wave reference (lut%u K=%u)\n", waves, inputs, Bits, width);
        waves_equal = waves_equal && equal;
        return true;
    };
    for (const unsigned waves : {1U, 2U, 4U, 8U})
        if (!compare_waves(kInputs, waves)) return false;
    for (const unsigned inputs : {1U, 16U, 17U, 37U, 64U, 65U, 113U})
        if (!compare_waves(inputs, 0U)) return false;

    const bool all = pack && pack16 && host_equal && ragged && lanes && f16 && waves_equal;
    std::printf("%s rot-lut%u-g32 K=%u outputs=%u tiles=%u inputs=%u: pack=bitwise M1..4==M5..64==host bitwise, "
                "f16 waves 1/2/4/8==reference bitwise, f16 worst %.3g of |sum|\n",
                all ? "PASS" : "FAIL", Bits, width, outputs, outputs * blocks, kInputs, worst);
    return all;
}

}  // namespace

int main() {
    std::mt19937 rng(20261209U);
    rl::Lut4Header fitted;
    fitted.table = {6, 19, 32, 46, 60, 77, 98, 127};
    rl::Lut6Header six, dense;
    for (unsigned i = 0; i < 32U; ++i) {
        six.table[i] = static_cast<std::int8_t>(3 + 4 * static_cast<int>(i));     // 3 .. 127
        dense.table[i] = static_cast<std::int8_t>(96 + static_cast<int>(i));      // 96 .. 127
    }
    bool all = probe();
    all = run<4>(2048U, 125U, rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table}, rng) && all;  // 1000 tiles
    all = run<4>(512U, 501U, fitted, rng) && all;                                                 // 1002 tiles
    all = run<4>(256U, 19U, fitted, rng) && all;                                                  // one tile per row, ragged N
    all = run<6>(2048U, 125U, six, rng) && all;
    all = run<6>(512U, 501U, dense, rng) && all;
    all = run<6>(256U, 19U, six, rng) && all;
    return all ? 0 : 1;
}

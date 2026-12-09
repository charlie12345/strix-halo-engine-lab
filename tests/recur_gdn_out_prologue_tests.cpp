// F9 gated delta output prologue (src/ops/recur/gated_delta_out_prologue.hpp): host oracle of the 4-lane gated RMS norm.
// 1. sum128_lane4 (in-lane strides 64 and 32, exchange strides 2 and 1 with the lower lane first, in-lane 4..1) is the
//    128-leaf halving tree of the serial norm (window::sum128) bit for bit, and so is the scan epilogue's lane layout
//    (window::key_sum: lane l holds channels l, l + 32, l + 64, l + 96). All four lanes of a group hold the root.
// 2. y = O * rsqrt(sum / 128 + eps) * g * sigmoid(z) from the 4-lane form equals the serial norm's y bit for bit, for
//    FP32 rows and for the FP16 operand rows (one RNE narrowing of the same float).
// 3. A reduction in another order differs on the same inputs (the comparison can fail).
// 4. The channel map is a bijection with 32 contiguous channels per stage and lane group; the row-panel-major raster
//    visits every (row, head) once, a whole 64-row strip at a time.
// Build: -ffp-contract=off -fno-fast-math (the device hides its adds from contraction; the products have no add to fuse).
#include "attn_core/recurrent_state.hpp"
#include "ops/recur/gated_delta_out_prologue.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace prologue = strix::ops::recur::out_prologue;
namespace rstate = strix::attn_core::rstate;

constexpr std::uint32_t kD = prologue::kHeadDim;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// Host exchange policy: the four lanes of one (row, head) group at once.
struct GroupOps {
    using V = std::array<float, prologue::kLanes>;
    V add(const V& lower, const V& upper) const {
        V out{};
        for (std::uint32_t p = 0; p < prologue::kLanes; ++p) out[p] = lower[p] + upper[p];
        return out;
    }
    template <unsigned D> V pair(const V& value) const {
        V out{};
        for (std::uint32_t p = 0; p < prologue::kLanes; ++p)
            out[p] = (p & D) != 0U ? value[p ^ D] + value[p] : value[p] + value[p ^ D];
        return out;
    }
};

// The serial norm's tree (window::sum128): t[l] = t[l] + t[l + h], h = 64 .. 1.
float halving_tree(const float* leaf) {
    float t[kD];
    for (std::uint32_t l = 0; l < kD; ++l) t[l] = leaf[l];
    for (std::uint32_t h = kD / 2U; h > 0U; h >>= 1U)
        for (std::uint32_t l = 0; l < h; ++l) t[l] = t[l] + t[l + h];
    return t[0];
}
// The scan epilogue's layout (window::key_sum): lane l holds channels l + 32 p; (p0 + p2) + (p1 + p3), then 16 .. 1.
float key_sum_layout(const float* leaf) {
    float lane[32];
    for (std::uint32_t l = 0; l < 32U; ++l) lane[l] = (leaf[l] + leaf[l + 64U]) + (leaf[l + 32U] + leaf[l + 96U]);
    for (std::uint32_t h = 16U; h > 0U; h >>= 1U)
        for (std::uint32_t l = 0; l < h; ++l) lane[l] = lane[l] + lane[l + h];
    return lane[0];
}
float lane4_sum(const float* leaf, bool& lanes_agree) {
    GroupOps::V square[prologue::kStages][prologue::kStageValues];
    for (std::uint32_t s = 0; s < prologue::kStages; ++s)
        for (std::uint32_t i = 0; i < prologue::kStageValues; ++i)
            for (std::uint32_t p = 0; p < prologue::kLanes; ++p) square[s][i][p] = leaf[prologue::channel(s, p, i)];
    const auto root = prologue::sum128_lane4(GroupOps{}, square);
    lanes_agree = same(root[0], root[1]) && same(root[0], root[2]) && same(root[0], root[3]);
    return root[0];
}
float inverse_rms(float sum, float epsilon) { return 1.0F / std::sqrt(sum / static_cast<float>(kD) + epsilon); }
float gated(float value, float inv, float weight, float z) {
    const float gate_value = 1.0F / (1.0F + std::exp(-z));
    return value * inv * weight * gate_value;
}

void check_norm() {
    std::mt19937 rng(0x5eed1234U);
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    const float scales[] = {1.0e-20F, 1.0e-6F, 1.0e-2F, 1.0F, 37.5F, 4.0e3F, 6.0e18F};
    bool tree = true, layout = true, lanes = true, rows32 = true, rows16 = true, other_differs = false;
    for (unsigned trial = 0; trial < 4096U; ++trial) {
        float o[kD], square[kD], z[kD], weight[kD];
        const float scale = scales[trial % std::size(scales)];
        for (std::uint32_t c = 0; c < kD; ++c) {
            // Mixed magnitudes inside a head make the reduction order observable.
            o[c] = unit(rng) * scale * (c % 7U == 0U ? 1024.0F : 1.0F);
            if (trial % 11U == 0U && c % 5U == 0U) o[c] = 0.0F;
            square[c] = o[c] * o[c];
            z[c] = rstate::f32_from_bf16(rstate::bf16_from_f32(unit(rng) * 9.0F));
            weight[c] = 1.0F + unit(rng) * 0.5F;
        }
        const float serial = halving_tree(square);
        bool agree = false;
        const float four = lane4_sum(square, agree);
        tree = tree && same(serial, four);
        lanes = lanes && agree;
        layout = layout && same(serial, key_sum_layout(square));
        float sequential = 0.0F;
        for (std::uint32_t c = 0; c < kD; ++c) sequential += square[c];
        other_differs = other_differs || !same(sequential, serial);
        const float epsilon = 1.0e-6F;
        const float inv_serial = inverse_rms(serial, epsilon), inv_four = inverse_rms(four, epsilon);
        for (std::uint32_t c = 0; c < kD; ++c) {
            const float a = gated(o[c], inv_serial, weight[c], z[c]), b = gated(o[c], inv_four, weight[c], z[c]);
            rows32 = rows32 && same(a, b);
            rows16 = rows16 && rstate::f16_from_f32(a) == rstate::f16_from_f32(b);
        }
    }
    check(tree, "4-lane sum of squares is the 128-leaf halving tree bit for bit");
    check(lanes, "all four lanes of a group hold the root");
    check(layout, "the scan epilogue's lane layout is the same tree");
    check(rows32, "4-lane gated norm rows equal the serial norm (FP32)");
    check(rows16, "4-lane gated norm rows equal the serial norm (FP16 operand)");
    check(other_differs, "a sequential sum differs on the same inputs (the oracle can fail)");
}

void check_layout() {
    std::array<unsigned, kD> seen{};
    bool contiguous = true;
    for (std::uint32_t s = 0; s < prologue::kStages; ++s) {
        std::uint32_t low = kD, high = 0U;
        for (std::uint32_t p = 0; p < prologue::kLanes; ++p)
            for (std::uint32_t i = 0; i < prologue::kStageValues; ++i) {
                const auto c = prologue::channel(s, p, i);
                if (c >= kD) { contiguous = false; continue; }
                ++seen[c];
                low = c < low ? c : low;
                high = c > high ? c : high;
            }
        contiguous = contiguous && low == 32U * s && high == 32U * s + 31U;
    }
    bool once = true;
    for (const auto n : seen) once = once && n == 1U;
    check(once, "every channel of a head belongs to exactly one (stage, lane, value)");
    check(contiguous, "a stage's four lanes cover 32 contiguous channels");

    bool raster = true;
    for (const std::uint32_t rows : {1U, 63U, 64U, 65U, 128U, 3456U, 11664U})
        for (const std::uint32_t heads : {1U, 16U, 32U}) {
            const auto blocks = prologue::blocks(rows, heads);
            std::vector<unsigned> cover(static_cast<std::size_t>(rows) * heads);
            std::uint32_t previous_strip = 0U;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const auto where = prologue::block(b, heads);
                raster = raster && where.first_row % prologue::kStripRows == 0U && where.head < heads &&
                    where.first_row >= previous_strip;
                previous_strip = where.first_row;
                for (std::uint32_t r = 0; r < prologue::kStripRows; ++r)
                    if (where.first_row + r < rows) ++cover[static_cast<std::size_t>(where.first_row + r) * heads + where.head];
            }
            for (const auto n : cover) raster = raster && n == 1U;
            raster = raster && blocks == prologue::strips(rows) * heads;
        }
    check(raster, "row-panel-major raster covers every (row, head) once, strip by strip");
}

}  // namespace

int main() {
    check_norm();
    check_layout();
    if (failures) return 1;
    std::printf("recur_gdn_out_prologue_tests: ok\n");
    return 0;
}

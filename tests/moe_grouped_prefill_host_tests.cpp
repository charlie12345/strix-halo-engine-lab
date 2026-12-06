#include "moe_core/grouped_policy.hpp"
#include "moe_core/kquant_code_operand.hpp"
#include "core/wmma_tiled_panel_plan.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <array>
#include <cmath>
#include <cstdio>

using namespace strix::moe_core;
struct HostDecodeOps { static constexpr unsigned marker = 7U; };
using Q4 = GroupedWeightDecode<GroupedWeightFormat::q4_k, HostDecodeOps>;
using Q2 = GroupedWeightDecode<GroupedWeightFormat::q2_k, HostDecodeOps>;
using IQX = GroupedWeightDecode<GroupedWeightFormat::iq2_xxs, HostDecodeOps>;
using IQS = GroupedWeightDecode<GroupedWeightFormat::iq2_s, HostDecodeOps>;
static_assert(!GroupedPrefillCore<Q4>::xor64);
static_assert(GroupedPrefillCore<Q4>::WeightDecode::marker == 7U);
static_assert(Q2::format != Q4::format && IQX::format != IQS::format);
static_assert(GroupedLdsRing<>::pitch == 72U);
using Xor = GroupedLdsRing<GroupedPrefillPolicy<true>>;
static_assert(Xor::pitch == 64U);
static_assert((64U+256U)*Xor::pitch*2U == 40960U);
static_assert((64U+256U)*GroupedLdsRing<>::pitch*2U == 46080U);
template<GroupedWeightFormat Format> constexpr bool trait_case() {
    using Decode = GroupedWeightDecode<Format, HostDecodeOps>;
    using Core = GroupedPrefillCore<Decode>;
    return Core::WeightDecode::format == Format && !Core::xor64;
}
static_assert(trait_case<GroupedWeightFormat::q4_k>());
static_assert(trait_case<GroupedWeightFormat::q5_k>());
static_assert(trait_case<GroupedWeightFormat::q2_k>());
static_assert(trait_case<GroupedWeightFormat::q5_1>());
static_assert(trait_case<GroupedWeightFormat::q8_0>());
static_assert(trait_case<GroupedWeightFormat::q2_0>());
static_assert(trait_case<GroupedWeightFormat::iq2_xxs>());
static_assert(trait_case<GroupedWeightFormat::iq2_s>());
static_assert(trait_case<GroupedWeightFormat::iq3_xxs>());
static_assert(trait_case<GroupedWeightFormat::iq3_s>());
static_assert(trait_case<GroupedWeightFormat::iq4_xs>());
static_assert(trait_case<GroupedWeightFormat::iq4_nl>());

constexpr bool mapping_matches() {
    // Every half, including both fragment halves, occupies the original slot.
    for (unsigned row = 0U; row < 256U; ++row) {
        bool seen[64]{};
        for (unsigned half = 0U; half < 64U; ++half) {
            const unsigned old = row*64U+((half/8U)^(row%8U))*8U+half%8U;
            const unsigned got = Xor::offset(row, half);
            if (got != old || got/64U != row || seen[got%64U]) return false;
            seen[got%64U] = true;
            if (GroupedLdsRing<>::offset(row, half) != row*72U+half) return false;
        }
    }
    return true;
}

static_assert(mapping_matches());
namespace {
namespace codes = strix::moe_core::kquant_code;
namespace bf16 = strix::numeric::bf16_bits;
namespace panels = strix::core::wmma_panel;

float round_bf16(float value) {
    return bf16::bf16_to_float(bf16::float_to_bf16(value));
}

// 24 prompt rows exercise an 8-row tail. Expert 0 is shared by all rows,
// while the routed expert moves across row/slot boundaries. K ends after two
// complete superblocks; the adjacent output guard detects a stray tail store.
bool code_chain() {
    constexpr unsigned rows = 24U, width = 512U, group = 32U;
    for (unsigned type : {12U, 13U, 14U}) {
        std::array<float, rows + 1U> result{};
        result.back() = -12345.0F;
        unsigned negative_hits = 0;
        for (unsigned r = 0; r < rows; ++r) {
            float reference = 0.0F, candidate = 0.0F, negative = 0.0F;
            for (unsigned slot = 0; slot < 2; ++slot) {
                const unsigned expert = slot ? 1U + r % 3U : 0U;
                const float route = slot ? 0.25F : 1.0F;
                float proj_ref = 0.0F, proj = 0.0F, proj_bad = 0.0F;
                const unsigned period = type == 14U && slot ? 16U : group;
                for (unsigned start = 0; start < width; start += period) {
                    const unsigned g = start / period;
                    const float d = g < (width / period) / 2U ? 0.00390625F : 0.0068359375F;
                    const float dm = 0.001953125F;
                    const unsigned sc = 5U + (g + expert) % 17U, mn = 3U + g % 7U;
                    const int signed_scale = static_cast<int>((g + expert) % 31U) - 19;
                    const bool q6 = type == 14U && slot;
                    const auto coeff = q6 ? codes::Affine{codes::q6_scale(d, signed_scale), 0.0F}
                                          : slot ? codes::affine(d, dm, sc, mn) : codes::Affine{d, 0.0F};
                    float dot = 0.0F, sum = 0.0F;
                    for (unsigned k = start; k < start + period; ++k) {
                        const float x = round_bf16(static_cast<float>(static_cast<int>((r + k) % 29U) - 9) / 32.0F);
                        const unsigned bits = (k * 7U + expert + g * 5U) % 256U;
                        const int q = !slot ? static_cast<int>(bits) - 128 : q6 ? static_cast<int>(bits % 64U) - 32
                            : static_cast<int>(bits % (type == 12U ? 16U : 32U));
                        const float qf = static_cast<float>(q);
                        const float w = !slot ? d * qf : q6 ? (d * static_cast<float>(signed_scale)) * qf
                            : std::fma(d * static_cast<float>(sc), qf, -(dm * static_cast<float>(mn)));
                        proj_ref = std::fma(w, x, proj_ref);
                        const float code = q6 ? 4.0F * qf : qf;
                        if (round_bf16(code) != code) return false;
                        dot = std::fma(x, round_bf16(code), dot);
                        sum += x;
                    }
                    proj = codes::fold_affine(proj, coeff, dot, sum);
                    proj_bad = codes::fold_affine(proj_bad, {coeff.scale, 0.0F},
                        q6 ? dot * 0.25F : dot, sum);
                }
                reference = std::fma(route, proj_ref, reference);
                candidate = std::fma(route, proj, candidate);
                negative = std::fma(route, proj_bad, negative);
            }
            result[r] = candidate;
            if (std::abs(result[r] - reference) > 2.0e-5F) return false;
            if (std::abs(negative - reference) > 0.01F) ++negative_hits;
        }
        if (result.back() != -12345.0F || negative_hits != rows) return false;
    }
    return true;
}
}

int main() {
    using Panel = panels::Tile<panels::WeightClass::gate_up_q4k, panels::Width::rows64>;
    constexpr auto linear = codes::panel_lds_census(Panel::pitch / 8U, false);
    constexpr auto xor_slots = codes::panel_lds_census(Panel::pitch / 8U, true);
    std::printf("MoE panel LDS b128 model (read/gate_a/down_a/b): linear %u/%u/%u/%u XOR %u/%u/%u/%u\n",
        linear.reads, linear.gate_writes, linear.down_writes, linear.code_writes,
        xor_slots.reads, xor_slots.gate_writes, xor_slots.down_writes, xor_slots.code_writes);
    const bool formats = strix::moe_q4k_a8::kquant_f16_weights_supported(12U, 12U, 14U) &&
        strix::moe_q4k_a8::kquant_f16_weights_supported(13U, 13U, 13U) &&
        !strix::moe_q4k_a8::kquant_f16_weights_supported(12U, 13U, 14U) &&
        !strix::moe_q4k_a8::kquant_f16_weights_supported(12U, 12U, 8U);
    const bool ok = formats && mapping_matches() && code_chain() && linear.reads == 1U && xor_slots.reads >= linear.reads;
    std::printf("MoE code/F32 fixture (Q4_K, Q5_K, Q6_K, Q8_0 shared, tail, dropped bias/scale control): %s\n",
        ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

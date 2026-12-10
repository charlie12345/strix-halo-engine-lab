// Grouped rot-lut rows probe: a window or cohort step of routed experts on bound rot-lut banks
// (src/moe_core/hip_moe_rot_lut_rows.inc) against the plain step of every row; every case must report 0 differing
// bytes, between the grouped step and the plain step and between the plain step's fused and separate gate / up /
// activation launches. Shapes: Qwen4 (H 2048, I 512, top-8) at the window sizes (2, 4, 8 strided rows) and the cohort rounds
// (8 .. 16 and 17 .. 32 rows, independent row bases), both widths and mixed widths, few experts (every expert holds
// more pairs than one lane group and than one pass), and a step wider than one down band.
#include "strix/hip_moe_experts_launcher.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>

int main() {
    using strix::moe_rot_lut_rows_probe::Case;
    const Case cases[] = {
        {4U, 4U, 2048U, 512U, 48U, 8U, 2U, false},
        {4U, 4U, 2048U, 512U, 48U, 8U, 4U, false},
        {4U, 4U, 2048U, 512U, 48U, 8U, 8U, false},
        {4U, 4U, 2048U, 512U, 48U, 8U, 8U, true},
        {4U, 4U, 2048U, 512U, 48U, 8U, 12U, true},
        {4U, 4U, 2048U, 512U, 48U, 8U, 16U, true},
        {4U, 4U, 2048U, 512U, 48U, 8U, 17U, true},
        {4U, 4U, 2048U, 512U, 48U, 8U, 24U, true},
        {4U, 4U, 2048U, 512U, 48U, 8U, 32U, true},
        {4U, 4U, 2048U, 512U, 8U, 8U, 5U, true},    // every expert in every row: 5 pairs, one more than a lane group
        {4U, 4U, 2048U, 512U, 8U, 8U, 40U, true},   // 40 pairs per expert: two passes
        {4U, 4U, 2048U, 512U, 12U, 8U, 128U, true}, // two down bands
        {6U, 6U, 2048U, 512U, 24U, 8U, 16U, true},
        {6U, 6U, 2048U, 512U, 24U, 8U, 8U, false},
        {4U, 6U, 2048U, 512U, 24U, 8U, 32U, true},
        {6U, 4U, 1024U, 256U, 16U, 4U, 9U, true},
        {4U, 4U, 256U, 256U, 4U, 1U, 1U, false},
    };
    int failures = 0;
    std::uint64_t seed = 0x524f544c5554524fULL;
    try {
        for (const auto& c : cases) {
            const auto r = strix::moe_rot_lut_rows_probe::run(c, seed++);
            const bool ok = r.status == 0U && r.slot_bytes != 0U && r.output_bytes != 0U && r.slot_differing_bytes == 0U &&
                r.output_differing_bytes == 0U && r.unfused_slot_differing_bytes == 0U && r.unfused_output_differing_bytes == 0U;
            failures += ok ? 0 : 1;
            std::printf("moe-rot-lut-rows probe gate_up_bits=%u down_bits=%u H=%u I=%u E=%u K=%u rows=%u addr=%s status=%u "
                "touched=%u max_pairs=%u slot_bytes=%llu differing_bytes=%llu output_bytes=%llu differing_bytes=%llu "
                "unfused_slot_differing=%llu unfused_output_differing=%llu %s\n",
                c.gate_up_bits, c.down_bits, c.hidden, c.intermediate, c.experts, c.top_k, c.rows, c.cohort ? "cohort" : "strided",
                r.status, r.touched, r.maximum_pairs, static_cast<unsigned long long>(r.slot_bytes),
                static_cast<unsigned long long>(r.slot_differing_bytes), static_cast<unsigned long long>(r.output_bytes),
                static_cast<unsigned long long>(r.output_differing_bytes),
                static_cast<unsigned long long>(r.unfused_slot_differing_bytes),
                static_cast<unsigned long long>(r.unfused_output_differing_bytes), ok ? "PASS" : "FAIL");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "moe-rot-lut-rows probe error: %s\n", e.what());
        return 2;
    }
    std::printf("moe-rot-lut-rows probe %s (%d failing cases)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}

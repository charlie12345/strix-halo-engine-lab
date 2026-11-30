#pragma once
// Contract-free R1 GDN decode step with explicit dims (no ModelContract): conv(k)+SiLU, beta/gate transform,
// q/k L2 norm (q scaled by 1/sqrt(head_dim)), recurrent step, gated RMSNorm. Rows run per row (bitwise
// independent of the window). Buffers are device pointers; qkv = [row][q|k|v] FP32 projection output,
// beta/gate = raw in_proj_b / in_proj_a outputs [row][value_heads], z = [row][value_heads*128].
// Gated-norm kind: sigmoid (Flash-Next) or swish (qwen35: core * rsqrt(..) * w * silu(z)).
// small_type: ggml kinds 0/1/30 = F32/F16/BF16 for conv/dt/a/norm. Home: shared (HIP core), launcher TU.
#include <cstdint>

namespace strix {
enum class HipGdnGatedNorm : std::uint32_t { sigmoid = 0, swish = 1 };
struct HipGdnDimsStep {
    float *qkv, *beta, *gate, *core, *matrix;
    const float* z;
    std::uint16_t* conv_state;  // [channels][kernel] bf16 bits
    const void *conv, *dt, *a, *norm;
    std::uint32_t small_type = 0, key_heads = 16, value_heads = 48, head_dim = 128, kernel = 4, rows = 1;
    float qk_epsilon = 1e-6F, rms_epsilon = 1e-6F;
    HipGdnGatedNorm norm_kind = HipGdnGatedNorm::swish;
    // Where the recurrence stores the state after the last row (same layout as `matrix`); nullptr = in place. The kernel
    // loads `matrix` once before any store, so out of place is bitwise the in-place result and leaves `matrix` intact
    // (a verify window's checkpoint, src/core/window_state_buffers.hpp).
    float* matrix_out = nullptr;
};
void hip_gdn_decode_step_dims(const HipGdnDimsStep& step, void* stream);
// Several slots' windows in ONE step (one launch per stage instead of one step per slot): group g owns rows
// [row0, row0 + rows) of the step's buffers (qkv / beta / gate / core / z, step.rows = the total) and its own conv history
// and recurrent state (matrix -> matrix_out, nullptr = in place). Every row runs the window forms of
// hip_gdn_decode_step_dims on its group's state, rows of a group in order: row r has the bits of its slot's lone window.
// step.conv_state / matrix / matrix_out are not read. Groups: 1..16, non-empty, consecutive.
inline constexpr std::uint32_t kHipGdnSlotGroups = 16;
struct HipGdnSlotGroup {
    std::uint32_t row0 = 0, rows = 0;
    std::uint16_t* conv_state = nullptr;
    const float* matrix = nullptr;
    float* matrix_out = nullptr;
};
struct HipGdnSlotGroups {
    std::uint32_t count = 0;
    HipGdnSlotGroup group[kHipGdnSlotGroups];
};
void hip_gdn_decode_step_slots(const HipGdnDimsStep& step, const HipGdnSlotGroups& groups, void* stream);
} // namespace strix

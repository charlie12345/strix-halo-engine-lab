#pragma once
// Routed MoE top-k merge contract (backend-neutral): the K-quant prompt merge's arithmetic, shared by its standalone
// kernel and by the fused HC inject prologue (src/core/lowprec_hip/hc_inject_norm.inc, Qpf2kRoutedMergeRows).
//
// routed[r][c] = BF16(sum over k ascending of w[r][k] * slot[r][k][c]), an FP32 fused multiply-add chain from 0 per
// element; the slot is FP32 or a BF16 route word widened exactly. Every element's chain is independent, so the order in
// which a kernel visits (k, element) pairs never changes a bit as long as each element sees k ascending.
// Zeroing forms (H32 experts or BF16 route slots): a row whose envelope status (or the CSR summary) reports an error
// stores zeros, and an element pair with a non-finite sum stores zeros and reports projection_nonfinite. Other forms
// report the status and keep the computed values.
#include <cstdint>

namespace strix::moe_merge {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MOE_MERGE_HD __host__ __device__
#else
#define STRIX_MOE_MERGE_HD
#endif

inline constexpr std::uint32_t projection_nonfinite = 8U; // envelope status bit (same value as the envelope's)
inline constexpr unsigned status_words_per_row = 64U;     // row r's status word at status + 64 r

// BF16 bits of one merged FP32 value: round to nearest even; an all-ones exponent keeps its upper half and marks a
// NaN whose dropped half is nonzero (bit 6), so a NaN never becomes an infinity.
STRIX_MOE_MERGE_HD constexpr std::uint32_t merge_bf16_bits(std::uint32_t u) {
    if ((u & 0x7f800000U) == 0x7f800000U) return (u >> 16U) | ((u & 0xffffU) != 0U ? 0x40U : 0U);
    return (u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U;
}

// Rows and pairs that store zeros: H32 experts or BF16 route slots.
STRIX_MOE_MERGE_HD constexpr bool zeroing_form(bool h32, bool bf16_slots) { return h32 || bf16_slots; }

// The fused HC prologue reads every routed slot of its rows once; the MoE pass must therefore have left all of them
// in its scratch (one pass over the inject rows, or the inject launched per pass on the pass's rows).
constexpr bool fused_inject_admitted(std::uint32_t pass_rows, std::uint32_t inject_rows, std::uint32_t top_k,
    std::uint32_t hidden) {
    return top_k != 0U && hidden % 256U == 0U && inject_rows != 0U && inject_rows <= pass_rows;
}

// ---- PF-2 caller binding (STRIX_QPF2K_MOE_FUSED_INJECT, EXACT schedule, default on, =0 off) ----
// A K-quant prompt pass that the prefill owner armed leaves its merge unlaunched and publishes this descriptor: the
// operands of the standalone merge (the pass scratch's route slots, row statuses and CSR summary, a pass-owned copy of
// the route weights) plus the routed row view the merge would have written. The folded HC inject + norm step that reads
// exactly that view takes it and runs the merge in its prologue; every other outcome launches the standalone merge
// first, so the routed row is always written before anything reads it.
struct DeferredMerge {
    const void* rawdots = nullptr;        // [row][top_k][hidden]: FP32, or BF16 route words (bf16_slots)
    const float* weights = nullptr;       // route weights, row r at weights + r * weight_stride bytes
    std::uint64_t weight_stride = 0;
    const unsigned* status = nullptr;     // envelope status words, row r at status + status_words_per_row * r
    const unsigned* csr_status = nullptr; // CSR summary word
    unsigned* status_or = nullptr;        // the step's status word (published to the deferred record after the merge)
    void* routed = nullptr;               // the routed BF16 row view the standalone merge writes
    std::uint64_t routed_stride = 0;
    std::uint32_t rows = 0, top_k = 0, hidden = 0;
    bool bf16_slots = false, h32 = false;
};

// The pass may leave its merge to the HC step: the switch is on, the owner armed this step (its combine + inject + HC
// steps fold and nothing else reads the routed row), the whole step is one pass (a later pass would overwrite the
// slots) and the fused prologue takes the geometry.
constexpr bool defer_admitted(bool enabled, bool armed, std::uint32_t pass_rows, std::uint32_t step_rows,
    std::uint32_t top_k, std::uint32_t hidden) {
    return enabled && armed && pass_rows == step_rows && fused_inject_admitted(pass_rows, step_rows, top_k, hidden);
}

// The HC step may take the descriptor: it combines exactly the deferred routed rows (same view, row count and width).
constexpr bool handoff_matches(const DeferredMerge& d, const void* routed, std::uint64_t routed_stride,
    std::uint32_t rows, std::uint32_t hidden) {
    return d.rawdots != nullptr && d.weights != nullptr && d.routed != nullptr && d.routed == routed &&
        d.routed_stride == routed_stride && d.rows == rows && d.hidden == hidden &&
        fused_inject_admitted(d.rows, rows, d.top_k, hidden);
}

// The MoE combine may take the descriptor instead (merge + shared add in one launch, the combined row written, the
// routed row never written or read): the same view rule as the HC step, since both replace the combine's routed read.
constexpr bool combine_matches(const DeferredMerge& d, const void* routed, std::uint64_t routed_stride,
    std::uint32_t rows, std::uint32_t hidden) {
    return handoff_matches(d, routed, routed_stride, rows, hidden);
}

// Who forms a deferred merge. The owner asks in this order: the folded HC prologue (merge + shared add + HC inject +
// inverse RMS, one launch), then the combine (merge + shared add, one launch; the inject + HC fold may still start at
// the inject step), then the standalone merge (the incumbent launches, the routed row written and read back).
enum class MergeTaker : std::uint8_t { standalone, hc_prologue, combine };
constexpr MergeTaker merge_taker(bool hc_prologue_took, bool combine_took) {
    return hc_prologue_took ? MergeTaker::hc_prologue : combine_took ? MergeTaker::combine : MergeTaker::standalone;
}
constexpr const char* merge_taker_name(MergeTaker taker) {
    return taker == MergeTaker::hc_prologue ? "fused-hc" : taker == MergeTaker::combine ? "fused-combine" : "standalone";
}

// Execution witness of the PF-2 binding in one prefill owner: routed full-T steps seen with the switch on, steps the
// owner armed, merges the pass left pending, and who formed each pending merge. deferred == hc_prologue + combine +
// standalone once every block completed; a run where PF-2 fires has hc_prologue + combine > 0.
struct FusedInjectCounts {
    std::uint64_t routed_steps = 0, armed = 0, deferred = 0, hc_prologue = 0, combine = 0, standalone = 0;
    constexpr void took(MergeTaker taker) noexcept {
        ++(taker == MergeTaker::hc_prologue ? hc_prologue : taker == MergeTaker::combine ? combine : standalone);
    }
    [[nodiscard]] constexpr std::uint64_t fused() const noexcept { return hc_prologue + combine; }
    [[nodiscard]] constexpr bool settled() const noexcept { return deferred == hc_prologue + combine + standalone; }
    constexpr FusedInjectCounts since(const FusedInjectCounts& before) const noexcept {
        return {routed_steps - before.routed_steps, armed - before.armed, deferred - before.deferred,
                hc_prologue - before.hc_prologue, combine - before.combine, standalone - before.standalone};
    }
};

// One pending deferred merge (the pass scratch holds one pass). Exactly one of fused() / combined() / flush() / drop()
// ends a pending merge: fused() after the HC prologue ran it, combined() after the fused combine ran it, flush() when
// the caller launches the standalone merge instead (returns its operands), drop() when the run failed and its rows are
// abandoned.
class DeferredMergeSlot {
public:
    [[nodiscard]] constexpr const DeferredMerge* pending() const noexcept { return held_ ? &merge_ : nullptr; }
    // A pass publishes its merge. A still-pending merge must be flushed first (its slots are about to be overwritten):
    // returns false, storing nothing, when one is pending.
    constexpr bool defer(const DeferredMerge& merge) noexcept {
        if (held_) return false;
        merge_ = merge; held_ = true; ++deferred_;
        return true;
    }
    constexpr bool fused() noexcept { return end(fused_); }
    constexpr bool combined() noexcept { return end(combined_); }
    // The operands to launch as the standalone merge, or nullptr when nothing is pending.
    constexpr const DeferredMerge* flush() noexcept { return end(flushed_) ? &merge_ : nullptr; }
    constexpr bool drop() noexcept { return end(dropped_); }
    [[nodiscard]] constexpr std::uint64_t deferred_count() const noexcept { return deferred_; }
    [[nodiscard]] constexpr std::uint64_t fused_count() const noexcept { return fused_; }
    [[nodiscard]] constexpr std::uint64_t combined_count() const noexcept { return combined_; }
    [[nodiscard]] constexpr std::uint64_t flushed_count() const noexcept { return flushed_; }
    [[nodiscard]] constexpr std::uint64_t dropped_count() const noexcept { return dropped_; }

private:
    constexpr bool end(std::uint64_t& counter) noexcept {
        if (!held_) return false;
        held_ = false; ++counter;
        return true;
    }
    DeferredMerge merge_{};
    bool held_ = false;
    std::uint64_t deferred_ = 0, fused_ = 0, combined_ = 0, flushed_ = 0, dropped_ = 0;
};

#undef STRIX_MOE_MERGE_HD

} // namespace strix::moe_merge

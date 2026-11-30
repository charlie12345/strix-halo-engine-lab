#pragma once
// Staged schedule of the exact selected-slot value chain (HIP body: attention_value_draft_kernel in
// src/hip_indexed_attention_launcher.hip). The chain itself is fixed: per (head, feature) one fused multiply-add per
// selected slot in ascending slot order, sum = fma(probability[head][slot], value[slot], sum). The schedule only moves
// data: slots are cut into blocks of Depth; block b's selected indices and probabilities are staged into LDS buffer
// b % 2 one block ahead of its value loads, and its value loads are issued one block ahead of its accumulation, so a
// block costs one memory round trip instead of two dependent ones (index, then value). Plain C++ on the host (tests).

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SVC_HD __host__ __device__
#else
#define STRIX_SVC_HD
#endif

namespace strix::attn::staged_value {

// Blocks of Depth slots that cover count selected slots (the last block may be partial).
STRIX_SVC_HD constexpr std::uint32_t blocks(std::uint32_t count, std::uint32_t depth) {
    return depth == 0U ? 0U : (count + depth - 1U) / depth;
}

// LDS buffer of block b (two buffers: block b + 2 is staged into the buffer block b has just released).
STRIX_SVC_HD constexpr std::uint32_t buffer(std::uint32_t block) { return block & 1U; }

// Staged words per block: Depth selected indices, then Depth probabilities for each of the G heads.
STRIX_SVC_HD constexpr std::uint32_t stage_items(std::uint32_t heads, std::uint32_t depth) { return (heads + 1U) * depth; }

// Staged word `item` of a block: offset in the block and row (0 = selected index, 1 + h = probability of head h).
struct StageItem {
    std::uint32_t offset;
    std::uint32_t row;
};
STRIX_SVC_HD constexpr StageItem stage_item(std::uint32_t item, std::uint32_t depth) {
    return {item % depth, item / depth};
}

// Slot read for (block first slot, offset): slots past the count read slot 0 (always valid); their products are
// never accumulated (active() is false), so the chain sees exactly the slots 0 .. count - 1 in ascending order.
STRIX_SVC_HD constexpr std::uint32_t read_slot(std::uint32_t first, std::uint32_t offset, std::uint32_t count) {
    return first + offset < count ? first + offset : 0U;
}
STRIX_SVC_HD constexpr bool active(std::uint32_t first, std::uint32_t offset, std::uint32_t count) {
    return first + offset < count;
}

} // namespace strix::attn::staged_value

#undef STRIX_SVC_HD

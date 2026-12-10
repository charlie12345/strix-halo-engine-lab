// Shared MoE core: the rot-lut weight-operand trait of the exact window union (hip_moe_exact_rows.inc). A step of a
// layer whose gate, up and down banks are a bound rot-lut pack (strix/hip_rot_lut_binding.hpp) runs on the union's own
// plan words (touched list, offsets, pair lists, Summary, status): the plan, the activation and the commit are the
// family's kernels, and only the weight operand differs.
//   rot_lut_rows_stage_hidden_kernel  A8 input stage of the step's rows (the pack_a8 block step), once per step;
//   rot_lut_rows_project_kernel       gate or up of every (row, slot) pair, grouped by touched expert;
//   rot_lut_rows_stage_slots_kernel   A8 input stage of every pair's activation row;
//   rot_lut_rows_down_kernel          down of every pair grouped by touched expert, then each row's slot-ordered sum.
// Single read. A wave owns one output row of one touched expert. It walks that matrix row once per pass of at most
// kRotLutRowsPass pairs: every tile is decoded once (core::rot_lut_bound::decode_tile) and applied to all the pairs of
// the pass. Gate and up keep the running sum of pair j in lane j (a register; a pair's row and sum reach the other
// lanes by a lane permute, no memory); down keeps the pair sums of its row band in LDS words that only lane 0 reads
// and writes. An expert with at most kRotLutRowsPass pairs (every expert of a step of up to kRotLutRowsPass rows
// with distinct routes per row) is read exactly once per step and matrix by gate and up, and every touched expert
// once per row band by down; there is no launch per expert and no walk per pair.
// One identity. Each (pair, output) element is the lane schedule of core::rot_lut_bound::routed_valu on the same
// staged row: tile_dot per tile, fold_tile from +0 in ascending tile order. The value of a row does not depend on the
// step, the pass or the lane group it ran in, so the plain step, a window and a cohort agree bit for bit.
// Lane groups. Inside a pass the pairs run in groups of a constant Lane (unrolled); a group position past the pass
// reads the group's first pair again and stores nothing, so no loop bound of the unrolled body depends on the data.
// Textual fragment included inside the launcher's namespace after hip_moe_exact_rows.inc; the including file provides
// the Addr forms, q51_known_rows::Summary and core/lowprec_hip/rot_lut_bound_kernels.hpp. Model launchers only bind
// and launch.
inline constexpr std::uint32_t kRotLutRowsPass = 32U;  // pairs of one walk of a matrix row (one per lane)
inline constexpr std::uint32_t kRotLutRowsLane = 4U;   // pairs of one unrolled group

// A bank on the device: experts x outputs rows of `width` columns, each expert with its own level table.
struct RotLutRowsBank {
    const std::uint8_t* tiles;
    const float* row_scale;
    const std::uint32_t* tables;  // experts x core::rot_lut_bound::kBoundTableWords
};
// Staged A8 rows: row i reads codes + i * (width / 8) and scales + i * (width / 256).
struct RotLutRowsInput {
    const core::iu4r_a8::ActivationWords* codes;
    const float* scales;
};

// Grid (width / 256, rows), one wave each: block b of row r of the step, rotated and coded as pack_a8 does.
template <template <class> class Addr>
__global__ __launch_bounds__(32) void rot_lut_rows_stage_hidden_kernel(Addr<const std::uint16_t> hidden, std::uint32_t width,
    core::iu4r_a8::ActivationWords* codes, float* scales) {
    const std::uint32_t r = blockIdx.y;
    const std::uint16_t* x = hidden.at(r, 0U);
    core::iu4r::stage_row_block(
        [x](unsigned k) { return __builtin_bit_cast(float, static_cast<std::uint32_t>(x[k]) << 16U); },
        threadIdx.x, blockIdx.x, codes + static_cast<std::size_t>(r) * (width / 8U),
        scales + static_cast<std::size_t>(r) * (width / weight::rot_lut::kTile));
}
// Grid (width / 256, rows x top_k), one wave each: block b of the activation row of pair p (the gate half of its
// [gate | up] slot after the family's activation).
template <template <class> class Addr>
__global__ __launch_bounds__(32) void rot_lut_rows_stage_slots_kernel(Addr<const float> slots, std::uint32_t top_k,
    std::uint32_t width, core::iu4r_a8::ActivationWords* codes, float* scales, const std::uint32_t* status) {
    if (*status != 0U) return;
    const std::uint32_t p = blockIdx.y;
    const float* x = slots.at(p / top_k, p % top_k);
    core::iu4r::stage_row_block([x](unsigned k) { return x[k]; }, threadIdx.x, blockIdx.x,
        codes + static_cast<std::size_t>(p) * (width / 8U), scales + static_cast<std::size_t>(p) * (width / weight::rot_lut::kTile));
}

// Gate or up of the step's pairs. Grid ((outputs + 7) / 8, touched experts upper bound); wave w of block x owns output
// 8 x + w of touched expert y. `input` holds the step's staged rows (row index = cohort row); pair p writes
// slots.at(row, slot)[role_offset + output].
template <unsigned Bits, template <class> class Addr, unsigned Lane = kRotLutRowsLane>
__global__ __launch_bounds__(256) void rot_lut_rows_project_kernel(RotLutRowsBank bank, RotLutRowsInput input,
    std::uint32_t width, std::uint32_t outputs, std::uint32_t top_k, std::uint32_t role_offset,
    const std::uint32_t* touched_list, const q51_known_rows::Summary* summary, const std::uint32_t* offsets,
    const std::uint32_t* pairs, Addr<float> slots, const std::uint32_t* status) {
    namespace fmt = weight::rot_lut;
    namespace kb = core::rot_lut_bound;
    using S = fmt::Storage<Bits>;
    static_assert(Lane != 0U && kRotLutRowsPass == 32U);
    if (*status != 0U || blockIdx.y >= summary->touched) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U, wave = static_cast<std::uint32_t>(threadIdx.x) / 32U;
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + wave;
    if (out >= outputs) return;  // wave-uniform
    const auto expert = touched_list[blockIdx.y];
    fmt::DeviceTable<Bits> table;
    __builtin_memcpy(&table, bank.tables + static_cast<std::size_t>(expert) * kb::kBoundTableWords, sizeof(table));
    const std::size_t matrix_row = static_cast<std::size_t>(expert) * outputs + out;
    const std::uint8_t* row = bank.tiles + matrix_row * S::row_bytes(width);
    const float row_scale = bank.row_scale[matrix_row];
    const std::uint32_t blocks = width / fmt::kTile, code_stride = width / 8U;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    for (auto first = begin; first < end; first += kRotLutRowsPass) {
        const std::uint32_t count = end - first < kRotLutRowsPass ? end - first : kRotLutRowsPass;
        // Lane j owns pair first + j of the pass: its row, its sum from +0 and its store.
        std::uint32_t pair = 0, pair_row = 0;
        if (lane < count) {
            pair = pairs[first + lane];
            pair_row = pair / top_k;
        }
        float sum = 0.0F;
        for (std::uint32_t block = 0; block < blocks; ++block) {
            const kb::DecodedTile tile = kb::decode_tile<Bits>(row + static_cast<std::size_t>(block) * S::tile_bytes, lane, table);
            for (std::uint32_t base = 0; base < count; base += Lane) {
                float next[Lane];
#pragma unroll
                for (unsigned l = 0; l < Lane; ++l) {
                    const int owner = static_cast<int>(base + l < count ? base + l : base);
                    const std::size_t r = static_cast<std::uint32_t>(__shfl(static_cast<int>(pair_row), owner, 32));
                    const float tile_sum = kb::tile_dot(tile, input.codes[r * code_stride + block * 32U + lane]);
                    next[l] = fmt::fold_tile(tile_sum, row_scale, input.scales[r * blocks + block], __shfl(sum, owner, 32));
                }
#pragma unroll
                for (unsigned l = 0; l < Lane; ++l)
                    if (lane == base + l && base + l < count) sum = next[l];
            }
        }
        if (lane < count) slots.at(pair_row, pair - pair_row * top_k)[role_offset + out] = sum;
    }
}

// Down of the step's pairs on the same lists. Grid ((outputs + 7) / 8, row bands), dynamic LDS of 8 x band_rows x
// top_k floats: wave w of block x owns output 8 x + w for the rows of band y. `input` holds the staged activation
// rows (row index = pair). The pair sums wait in LDS (lane 0 owns them; a pair belongs to one expert, so its sum
// starts from +0 at that expert's first tile); then each row's chain current = current + sum_s * w_s runs over its
// slots in slot order from +0 and is stored once (the family's accumulation).
template <unsigned Bits, template <class> class Addr, unsigned Lane = kRotLutRowsLane>
__global__ __launch_bounds__(256) void rot_lut_rows_down_kernel(RotLutRowsBank bank, RotLutRowsInput input,
    Addr<const float> route_weights, std::uint32_t top_k, std::uint32_t width, std::uint32_t outputs,
    const std::uint32_t* touched_list, const q51_known_rows::Summary* summary, const std::uint32_t* offsets,
    const std::uint32_t* pairs, std::uint32_t active, std::uint32_t band_rows, Addr<float> accumulation,
    const std::uint32_t* status) {
    namespace fmt = weight::rot_lut;
    namespace kb = core::rot_lut_bound;
    using S = fmt::Storage<Bits>;
    static_assert(Lane != 0U);
    extern __shared__ float band_sums[];
    if (*status != 0U) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U, wave = static_cast<std::uint32_t>(threadIdx.x) / 32U;
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + wave;
    if (out >= outputs) return;  // wave-uniform
    const auto band_begin = static_cast<std::uint32_t>(blockIdx.y) * band_rows;
    const auto band_end = band_begin + band_rows < active ? band_begin + band_rows : active;
    const auto pair_begin = band_begin * top_k, pair_end = band_end * top_k;
    float* const sums = band_sums + wave * band_rows * top_k;  // only lane 0 of this wave reads and writes its slice
    const std::uint32_t blocks = width / fmt::kTile, code_stride = width / 8U;
    const auto touched = summary->touched;
    for (std::uint32_t t = 0; t < touched; ++t) {
        const auto expert = touched_list[t];
        fmt::DeviceTable<Bits> table;
        __builtin_memcpy(&table, bank.tables + static_cast<std::size_t>(expert) * kb::kBoundTableWords, sizeof(table));
        const std::size_t matrix_row = static_cast<std::size_t>(expert) * outputs + out;
        const std::uint8_t* row = bank.tiles + matrix_row * S::row_bytes(width);
        const float row_scale = bank.row_scale[matrix_row];
        const auto begin = offsets[expert], end = offsets[expert + 1U];
        for (std::uint32_t block = 0; block < blocks; ++block) {
            const kb::DecodedTile tile = kb::decode_tile<Bits>(row + static_cast<std::size_t>(block) * S::tile_bytes, lane, table);
            for (auto base = begin; base < end; base += Lane) {
                std::uint32_t index[Lane];
                bool live[Lane];
                float next[Lane];
#pragma unroll
                for (unsigned l = 0; l < Lane; ++l) {
                    const std::size_t p = pairs[base + l < end ? base + l : base];
                    live[l] = base + l < end && p >= pair_begin && p < pair_end;
                    index[l] = live[l] ? static_cast<std::uint32_t>(p) - pair_begin : 0U;
                    const float tile_sum = kb::tile_dot(tile, input.codes[p * code_stride + block * 32U + lane]);
                    // Lane 0 carries the sum; the other lanes' value is never stored.
                    const float prior = block == 0U || lane != 0U ? 0.0F : sums[index[l]];
                    next[l] = fmt::fold_tile(tile_sum, row_scale, input.scales[p * blocks + block], prior);
                }
#pragma unroll
                for (unsigned l = 0; l < Lane; ++l)
                    if (lane == 0U && live[l]) sums[index[l]] = next[l];
            }
        }
    }
    if (lane != 0U) return;
    for (std::uint32_t r = band_begin; r < band_end; ++r) {
        const float* w = route_weights.at(r, 0U);
        float current = 0.0F;
        for (std::uint32_t s = 0; s < top_k; ++s)
            current = __fadd_rn(current, __fmul_rn(sums[(r - band_begin) * top_k + s], w[s]));
        accumulation.at(r, 0U)[out] = current;
    }
}

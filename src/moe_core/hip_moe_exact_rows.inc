// Shared MoE core: the exact window routed-rows kernels (union summary, grouped gate/up on the wave-rows chunk and
// tree helpers, commit). Textual fragment included inside the launcher's namespace; the including file provides
// ExactAddr, WeightKind, q51_known_rows::Summary, the q4k / q51 wave chunks, virtual256_tree and the load / store
// helpers. Model launchers only bind and launch.
// The completion Summary of the union (hip_known_prefix_window check_completion): batches are each expert's pairs in
// chunks of at most min(rows, 8); unique rows per expert from the pair lists.
__global__ void exact_rows_summary_kernel(const std::uint32_t* offsets, const std::uint32_t* pairs, std::uint32_t experts,
    std::uint32_t top_k, std::uint32_t rows, std::uint32_t active, const std::uint32_t* status, q51_known_rows::Summary* s,
    std::uint32_t* touched_list) {
    // Fields in place (the header was cleared with the lists): no private copy of the histograms. touched_list (the
    // fill cursor, dead after the fill) receives the touched experts in ascending order; s->touched is their count.
    if (threadIdx.x != 0U || blockIdx.x != 0U) return;
    const auto bad = *status;
    s->status = bad; s->version = 1U; s->logical_rows = active; s->assignments = active * top_k;
    const auto cap = rows < 8U ? rows : 8U;
    std::uint32_t touched = 0, maximum = 0, duplicates = 0, batches = 0;
    for (std::uint32_t e = 0; e < experts && bad == 0U; ++e) {
        const auto n = offsets[e + 1U] - offsets[e];
        if (!n) continue;
        touched_list[touched++] = e;
        if (n > maximum) maximum = n;
        std::uint32_t seen = 0;
        for (auto i = offsets[e]; i < offsets[e + 1U]; ++i) seen |= 1U << (pairs[i] / top_k);
        const auto unique = static_cast<std::uint32_t>(__popc(seen));
        ++s->rows_per_expert_histogram[unique - 1U];
        duplicates += n - unique;
        batches += n / cap + (n % cap ? 1U : 0U);
        s->batch_size_histogram[cap - 1U] += n / cap;
        if (n % cap) ++s->batch_size_histogram[n % cap - 1U];
    }
    s->touched = touched; s->maximum_assignments = maximum; s->duplicate_assignments = duplicates; s->batches = batches;
}
// Gate/up of the window's (row, slot) pairs grouped by touched expert: blockIdx.y = touched expert index, z = role
// (gate, up), one output row per wave; the expert's pairs in list order through the wave-rows leaf chains + virtual256_tree, the serial per-row
// arithmetic, so each weight row is read from DRAM once per window and the later pairs hit the cache.
template <WeightKind Kind>
__global__ __launch_bounds__(256) void exact_rows_gate_up_kernel(ExactAddr<const std::uint16_t> input, std::uint32_t top_k,
    const void* gate, const void* up, std::uint32_t input_width, std::uint32_t output_width, const std::uint32_t* touched_list,
    const q51_known_rows::Summary* summary, const std::uint32_t* offsets, const std::uint32_t* pairs, ExactAddr<float> slots,
    const std::uint32_t* status) {
    if (*status != 0U || blockIdx.y >= summary->touched) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (out >= output_width) return;  // wave-uniform
    const auto expert = touched_list[blockIdx.y];
    const auto role = static_cast<std::uint32_t>(blockIdx.z);
    const void* weights = role == 0U ? gate : up;
    const auto row = static_cast<std::uint64_t>(expert) * output_width + out;
    for (auto i = offsets[expert]; i < offsets[expert + 1U]; ++i) {
        const auto p = pairs[i];
        const std::uint16_t* in = input.at(p / top_k, 0U);
        const std::uint64_t rows[1] = {row};
        float partial[1][8] = {};
        // wave_rows_gate_up_kernel's leaf loop at Rows = 1 (q4k_wave_chunk / load_weight, the same chains).
        for (std::uint32_t chunk = 0; chunk < input_width; chunk += 256U) {
            if constexpr (Kind == WeightKind::q4_k) {
                if (input_width % 256U == 0U) {
                    q4k_wave_chunk<1U>(in, weights, input_width, rows, chunk, lane, partial);
                    continue;
                }
            }
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const auto feature = chunk + 8U * lane + j;
                if (feature < input_width)
                    partial[0][j] += load_activation(&in[feature]) * load_weight<Kind>(weights, input_width, row, feature);
            }
        }
        virtual256_tree(partial[0], lane);
        if (lane == 0U) slots.at(p / top_k, p % top_k)[role * output_width + out] = partial[0][0];
    }
}
// Rows from active on are left out of the union: their routed output is zero (the caller never accepts them).
__global__ void exact_rows_commit_kernel(ExactAddr<const float> accumulation, ExactAddr<std::uint16_t> output,
    std::uint32_t hidden_size, std::uint32_t active, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto index = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (index < hidden_size) store_activation(&output.at(r, 0U)[index], r < active ? accumulation.at(r, 0U)[index] : 0.0F);
}

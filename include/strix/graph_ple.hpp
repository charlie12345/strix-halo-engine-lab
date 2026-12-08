#pragma once
#include "strix/graph_inputs.hpp"
#include "strix/ple_embedding_lookup.hpp"

namespace strix {
void validate_graph_ple_bindings(const PleHistoryHashContract&, std::uint32_t vocabulary_size,
    std::uint64_t context_tokens, const RuntimeTensorBinding& table,
    const GraphDynamicArguments&, const ExecutionMemoryBinding& status,
    const ExecutionBufferAddress& gathered, const ExecutionMemoryBinding& history_input,
    const ExecutionMemoryBinding& history_output,
    // GGML type of the resident table; its stored row bytes come from ple_resident_row_bytes
    // (BF16 and Q8_0 are admitted). The gathered rows stay BF16 (row_bytes = head_dim * 2).
    std::uint32_t table_ggml_type = 30U);
}

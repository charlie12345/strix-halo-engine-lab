#include "strix/graph_ple.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/ple_table.hpp"
#include "strix/weight/formats/ggml_exact.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix;

static_assert(ple_resident_row_bytes(30U, 16U) == 32U && ple_resident_row_bytes(8U, 64U) == 68U);
static_assert(!ple_resident_row_bytes(8U, 16U) && !ple_resident_row_bytes(7U, 64U) &&
              !ple_resident_row_bytes(20U, 64U) && ple_stored_row_bytes(20U, 64U) == 36U);

// Host emulation of graph_ple_gather_kernel<TableType> (src/hip_ple_launcher.hip) for one row set:
// the same n-gram cut, mixing, head row and table addressing. Returns false where the kernel sets
// its status (invalid input or a non-finite Q8_0 block scale).
bool resident_gather(const PleHistoryHashContract& h, std::uint32_t type, std::span<const std::byte> table,
    std::uint32_t token, std::uint64_t position, std::span<const std::uint32_t> previous,
    std::uint32_t vocabulary, std::span<std::uint16_t> gathered) {
    std::uint64_t values[8]{token};
    bool cut = false;
    for (std::uint32_t shift = 1; shift < h.ngram_size; ++shift) {
        const auto value = position == 0 ? h.eos_token_id : previous[h.ngram_size - 1U - shift];
        if (value >= vocabulary) return false;
        cut = cut || value == h.eos_token_id;
        values[shift] = cut ? h.eos_token_id : value;
    }
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(table.data());
    for (std::uint32_t element = 0; element < h.head_count * h.head_dim; ++element) {
        const auto head = element / h.head_dim;
        const auto ngram = head / h.heads_per_ngram + 2U;
        auto mixed = values[0] * h.multipliers[0];
        for (std::uint32_t shift = 1; shift < ngram; ++shift) mixed ^= values[shift] * h.multipliers[shift];
        const auto row = mixed % h.head_vocab_sizes[head] + h.head_offsets[head];
        const auto feature = element % h.head_dim;
        if (type == 30U) {
            const auto* word = bytes + (row * h.head_dim + feature) * 2U;
            gathered[element] = static_cast<std::uint16_t>(word[0] | (word[1] << 8U));
        } else {
            const auto* block = bytes + (row * (h.head_dim / 32U) + feature / 32U) * 34U;
            if ((weight::ggml_exact::load16(block) & 0x7c00U) == 0x7c00U) return false;
            gathered[element] =
                numeric::bf16_bits::float_to_bf16(weight::ggml_exact::q8_0_value(block, feature % 32U));
        }
    }
    return true;
}

std::vector<std::uint16_t> file_lookup(const PleHistoryHashContract& h, const PleHistoryHashResult& hash,
    const ManifestTensor& manifest, const RuntimeTensorBinding& mapping) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(h.head_count) * h.head_dim);
    FileMappedPleEmbeddingLookupBackend backend;
    const PleEmbeddingLookupRequest request{std::span<const std::uint64_t>(hash.row_ids.data(), hash.row_count),
        h.row_bytes, &manifest, &mapping};
    backend.finish(backend.start(request), std::as_writable_bytes(std::span(out)));
    return out;
}

// The resident gather of a Q8_0 table gives the host file lookup's bits for the same token
// history: hash rows (hash_ple_token) and decoded BF16 rows (FileMappedPleEmbeddingLookupBackend).
void resident_matches_file_lookup() {
    PleHistoryHashContract h;
    h.ngram_size = 3; h.heads_per_ngram = 2; h.head_count = 4; h.head_dim = 64; h.row_bytes = 128;
    h.eos_token_id = 1;
    h.multipliers[0] = 0x9e3779b1ULL; h.multipliers[1] = 0x85ebca77ULL; h.multipliers[2] = 0xc2b2ae3dULL;
    const std::array<std::uint64_t, 4> vocab{5, 7, 3, 6};
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        h.head_offsets[i] = offset; h.head_vocab_sizes[i] = vocab[i]; offset += vocab[i];
    }
    h.minimum_table_rows = offset;
    std::vector<std::byte> table(static_cast<std::size_t>(h.minimum_table_rows * ple_resident_row_bytes(8U, h.head_dim)));
    for (std::size_t block = 0; block < table.size() / 34U; ++block) {
        const auto scale = static_cast<std::uint16_t>(0x2c00U + (block * 0x95U) % 0x2400U);  // finite fp16
        table[block * 34U] = static_cast<std::byte>(scale & 255U);
        table[block * 34U + 1U] = static_cast<std::byte>(scale >> 8U);
        for (std::size_t e = 0; e < 32U; ++e)
            table[block * 34U + 2U + e] = static_cast<std::byte>((e * 29U + block * 53U) % 256U);
    }
    ManifestTensor manifest;
    manifest.name = "per_layer_token_embd.weight";
    manifest.role = TensorRole::ngram_table;
    manifest.ggml_type = 8;
    manifest.dimensions = {h.head_dim, h.minimum_table_rows};
    manifest.byte_size = table.size();
    RuntimeTensorBinding mapping;
    mapping.storage = RuntimeTensorStorage::file_mapped;
    mapping.address = reinterpret_cast<std::uintptr_t>(table.data());
    mapping.bytes = table.size();
    mapping.allocation_generation = 1;
    struct Case { std::uint32_t token; std::uint64_t position; std::array<std::uint32_t, 2> previous; };
    const std::array<Case, 5> cases{{{4, 0, {0, 0}}, {9, 3, {7, 2}}, {2, 5, {1, 8}}, {11, 6, {5, 1}}, {1, 7, {3, 3}}}};
    for (const auto& c : cases) {
        auto previous = c.previous;
        if (c.position == 0) previous.fill(h.eos_token_id);
        const auto hash = hash_ple_token(h, c.token, previous);
        if (hash.row_count != h.head_count) throw std::runtime_error("PLE hash row count differs from the head count");
        const auto file = file_lookup(h, hash, manifest, mapping);
        std::vector<std::uint16_t> resident(file.size());
        if (!resident_gather(h, 8U, table, c.token, c.position, c.previous, 16, resident) || resident != file)
            throw std::runtime_error("resident Q8_0 PLE gather differs from the file lookup");
    }
    // A non-finite block scale fails both routes: the file lookup throws, the resident gather sets status.
    const std::array<std::uint32_t, 2> history{7, 2};
    const auto hash = hash_ple_token(h, 9, history);
    table[static_cast<std::size_t>(hash.row_ids[0] * ple_resident_row_bytes(8U, h.head_dim)) + 1U] =
        static_cast<std::byte>(0x7cU);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(h.head_count) * h.head_dim);
    if (resident_gather(h, 8U, table, 9, 3, history, 16, out))
        throw std::runtime_error("resident Q8_0 PLE gather accepted a non-finite scale");
    bool thrown = false;
    try { (void)file_lookup(h, hash, manifest, mapping); } catch (const std::invalid_argument&) { thrown = true; }
    if (!thrown) throw std::runtime_error("file PLE lookup accepted a non-finite Q8_0 scale");
}
}  // namespace

int main() try {
    using namespace strix;
    PleHistoryHashContract h;
    h.ngram_size = 3; h.heads_per_ngram = 1; h.head_count = 2;
    h.head_dim = 16; h.row_bytes = 32; h.eos_token_id = 1;
    h.head_offsets[0] = 0; h.head_vocab_sizes[0] = 11;
    h.head_offsets[1] = 11; h.head_vocab_sizes[1] = 13; h.minimum_table_rows = 24;
    RuntimeTensorBinding table{0, RuntimeTensorStorage::resident, 0x1000, 768, 1, 0};
    auto args = bind_graph_inputs(graph_input_layout(1), ExecutionMemoryBinding{7, 0x2000, 16, 2});
    ExecutionMemoryBinding status{7, 0x3000, 4, 3}, previous{7, 0x4000, 8, 4}, next{7, 0x5000, 8, 5};
    ExecutionBufferAddress gathered;
    gathered.address = 0x6000; gathered.bytes = 64; gathered.allocation_generation = 6; gathered.use.generation = 1;
    auto validate = [&] { validate_graph_ple_bindings(h, 64, 128, table, args, status, gathered, previous, next); };
    validate();
    auto rejects = [&](const std::function<void()>& mutate, const std::function<void()>& restore) {
        mutate(); bool rejected = false;
        try { validate(); } catch (const std::exception&) { rejected = true; }
        restore(); if (!rejected) throw std::runtime_error("invalid graph PLE binding accepted");
    };
    rejects([&]{ table.storage = RuntimeTensorStorage::file_mapped; }, [&]{ table.storage = RuntimeTensorStorage::resident; });
    rejects([&]{ table.bytes = 767; }, [&]{ table.bytes = 768; });
    rejects([&]{ next.arena_base = previous.arena_base; }, [&]{ next.arena_base = 0x5000; });
    rejects([&]{ status.execution_identity = 8; }, [&]{ status.execution_identity = 7; });
    rejects([&]{ previous.allocation_generation = 0; }, [&]{ previous.allocation_generation = 4; });
    rejects([&]{ gathered.bytes = 63; }, [&]{ gathered.bytes = 64; });
    rejects([&]{ h.head_vocab_sizes[1] = 14; }, [&]{ h.head_vocab_sizes[1] = 13; });
    rejects([&]{ h.eos_token_id = 64; }, [&]{ h.eos_token_id = 1; });
    rejects([&]{ args.position_offset = 0; }, [&]{ args.position_offset = 8; });
    // Table formats: head_dim 16 is not a whole Q8_0 block, and only BF16 / Q8_0 are resident-gathered.
    auto validate_type = [&](std::uint32_t type) {
        validate_graph_ple_bindings(h, 64, 128, table, args, status, gathered, previous, next, type);
    };
    auto refuses = [&](std::uint32_t type) {
        bool rejected = false;
        try { validate_type(type); } catch (const std::exception&) { rejected = true; }
        if (!rejected) throw std::runtime_error("graph PLE admitted an unsupported table format");
    };
    for (const std::uint32_t type : {8U, 7U, 20U, 0U}) refuses(type);
    // Q8_0 with whole blocks: 24 rows x 34 bytes; gathered rows stay BF16 (2 heads x 64 bytes).
    h.head_dim = 32; h.row_bytes = 64; gathered.bytes = 128; table.bytes = 24U * 34U;
    validate_type(8U);
    refuses(30U);  // BF16 needs 24 x 64 bytes
    table.bytes = 24U * 34U - 1U; refuses(8U); table.bytes = 24U * 34U;
    gathered.bytes = 127; refuses(8U); gathered.bytes = 128;
    refuses(7U);
    refuses(20U);
    table.bytes = 24U * 64U;
    validate_type(30U);
    validate_type(8U);  // a larger resident view still holds the Q8_0 rows
    resident_matches_file_lookup();
    std::cout << "graph PLE preflight and resident Q8_0 table tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
}

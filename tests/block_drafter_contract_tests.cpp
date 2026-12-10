// Block drafter checkpoint contract (strix/spec/dflash/block_drafter_contract.hpp): the declaration of the Qwen
// contracts from the specification and from the generated constants (equal), the check of a checkpoint's config and
// tensor directory with every difference named, and the GGUF reader on a file written here (header and directory
// only). Host only; no model file.
#include "strix/profiles/qwen_drafter.hpp"
#include "strix/spec/dflash/block_drafter_contract.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace bd = strix::spec::dflash;

namespace {
#define BLOCK_CHECK(c, ...)                                                                                            \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                  \
            std::fprintf(stderr, __VA_ARGS__);                                                                         \
            std::fprintf(stderr, "\n");                                                                                \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

// A small target and its drafter: two taps of an 8-wide target, one drafter layer, convolution and selector present.
constexpr const char* kTarget =
    "schema = \"strix-model/v1\"\nname = \"toy\"\n"
    "[dims]\nhidden = 8\nvocab = 64\nlayers = 6\n"
    "[hc]\ncount = 2\n"
    "[drafter.policy.block_contract]\nfamily = \"dflash2\"\nlayers = 1\ntap_layers = [1, 4]\n"
    "tap_point = \"post_mix_stream0\"\nlinear_storage = \"f16\"\nkv_storage = \"f32\"\nblock_rows = [4, 8]\n"
    "shortlist_static_rows = 16\nshortlist_dynamic_rows = 8\nshortlist_control = [60, 64]\n";
constexpr const char* kDrafter =
    "{\"hidden_size\":8,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,\"intermediate_size\":16,"
    "\"num_hidden_layers\":1,\"vocab_size\":64,\"hidden_act\":\"silu\",\"is_causal\":false,"
    "\"dflash_config\":{\"block_size\":8,\"mask_token_id\":63,\"target_layer_ids\":[1,4],\"conv_kernel_size\":2,"
    "\"conv_group_size\":4,\"selector_rank\":4,\"selector_top_k\":4}}";

std::vector<bd::BlockDrafterTensor> directory(const bd::BlockDrafterContract& contract, const bd::Config& config) {
    std::vector<bd::BlockDrafterTensor> out;
    for (const auto& [name, extents] : bd::inventory(config)) {
        std::uint32_t type = 0U;  // norms, kernels and codebooks: F32
        const auto role = bd::block_drafter_role(name);
        if (role == bd::BlockDrafterRole::linear) type = *bd::storage_wire_type(contract.linear_storage);
        if (role == bd::BlockDrafterRole::kv) type = *bd::storage_wire_type(contract.kv_storage);
        std::uint64_t elements = 1U;
        for (const auto extent : extents) elements *= extent;
        out.push_back({name, type, extents, elements * (type == 1U ? 2U : 4U)});
    }
    return out;
}

bool names(const bd::BlockDrafterAdmission& admission, const char* text) {
    return admission.reason().find(text) != std::string::npos;
}

template <class T> void put(std::string& out, T value) { out.append(reinterpret_cast<const char*>(&value), sizeof value); }
void put_text(std::string& out, const std::string& text) {
    put<std::uint64_t>(out, text.size());
    out += text;
}
// GGUF v3: string metadata, then the tensor directory (ggml dimension order: innermost first), then zero payloads.
std::filesystem::path write_gguf(const std::string& name, const std::vector<bd::BlockDrafterTensor>& tensors,
    const char* config, const std::string& prefix = {}) {
    std::string out = "GGUF";
    put<std::uint32_t>(out, 3U);
    put<std::uint64_t>(out, tensors.size());
    put<std::uint64_t>(out, config != nullptr ? 2U : 1U);
    put_text(out, "general.architecture");
    put<std::uint32_t>(out, 8U);
    put_text(out, "dflash2");
    if (config != nullptr) {
        put_text(out, std::string(bd::embedded_config_key));
        put<std::uint32_t>(out, 8U);
        put_text(out, config);
    }
    std::uint64_t offset = 0U;
    for (const auto& tensor : tensors) {
        put_text(out, prefix + tensor.name);
        put<std::uint32_t>(out, static_cast<std::uint32_t>(tensor.extents.size()));
        for (auto it = tensor.extents.rbegin(); it != tensor.extents.rend(); ++it) put<std::uint64_t>(out, *it);
        put<std::uint32_t>(out, tensor.wire_type);
        put<std::uint64_t>(out, offset);
        offset += (tensor.bytes + 31U) / 32U * 32U;
    }
    out.resize((out.size() + 31U) / 32U * 32U, '\0');
    out.resize(out.size() + offset, '\0');
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(out.data(), static_cast<std::streamsize>(out.size()));
    return path;
}

void test_declarations() {
    const std::string root = STRIX_SOURCE_DIR;
    for (const char* model : {"qwen4-35b-a3b", "qwen3.8-flash-next"}) {
        const auto described = bd::block_drafter_contract(
            strix::model_description::load(root + "/models/" + model + ".toml"));
        const auto compiled = strix::qwen::drafter::block_drafter_contract(model);
        BLOCK_CHECK(described && compiled, "%s declares a block drafter contract", model);
        BLOCK_CHECK(described->family == compiled->family && described->layers == compiled->layers &&
            described->target_hidden == compiled->target_hidden && described->target_vocab == compiled->target_vocab &&
            described->target_layers == compiled->target_layers && described->target_streams == compiled->target_streams &&
            described->tap_layers == compiled->tap_layers && described->tap_point == compiled->tap_point &&
            described->linear_storage == compiled->linear_storage && described->kv_storage == compiled->kv_storage &&
            described->block_rows == compiled->block_rows &&
            described->shortlist.static_rows == compiled->shortlist.static_rows &&
            described->shortlist.dynamic_rows == compiled->shortlist.dynamic_rows &&
            described->shortlist.control_ranges == compiled->shortlist.control_ranges &&
            described->shortlist.control[0].begin == compiled->shortlist.control[0].begin &&
            described->shortlist.control[0].end == compiled->shortlist.control[0].end,
            "%s: TOML and constants differ", model);
        BLOCK_CHECK(compiled->taps().tap_width() == compiled->target_hidden * compiled->tap_layers.size(), "tap plane");
    }
    // The published Flash Next drafter: five layers, taps 5 .. 45 of 48, block 8.
    const auto next = *strix::qwen::drafter::block_drafter_contract("qwen3.8-flash-next");
    BLOCK_CHECK(next.layers == 5U && next.tap_layers == std::vector<std::uint32_t>({5U, 15U, 25U, 35U, 45U}) &&
        next.target_layers == 48U && next.target_hidden == 2560U && next.block_rows == std::vector<std::uint32_t>({8U}),
        "flash next contract");
    BLOCK_CHECK(!strix::qwen::drafter::block_drafter_contract("qwen3.8-27b"), "an undeclared contract binds none");
    BLOCK_CHECK(!bd::block_drafter_contract(std::string_view{}), "an empty declaration has no contract");
    // Malformed declarations are refused by name.
    const auto refused = [](std::string text, const char* expect) {
        try {
            (void)bd::block_drafter_contract(std::string_view(text));
        } catch (const std::exception& error) {
            return std::string(error.what()).find(expect) != std::string::npos;
        }
        return false;
    };
    const std::string target = kTarget;
    const auto replaced = [&](const std::string& from, const std::string& to) {
        auto text = target;
        text.replace(text.find(from), from.size(), to);
        return text;
    };
    BLOCK_CHECK(refused(replaced("tap_layers = [1, 4]", "tap_layers = [1, 6]"), "tap layer past"), "tap past the target");
    BLOCK_CHECK(refused(replaced("block_rows = [4, 8]", "block_rows = [8, 4]"), "ascending"), "descending block rows");
    BLOCK_CHECK(refused(replaced("\"f16\"", "\"q3_x\""), "storage class"), "unknown storage class");
    BLOCK_CHECK(refused(replaced("post_mix_stream0", "somewhere"), "tap_point"), "unknown tap point");
    BLOCK_CHECK(refused(replaced("layers = 1\n", ""), "layers"), "missing layers");
    BLOCK_CHECK(refused(replaced("shortlist_control = [60, 64]", "shortlist_control = [60]"), "pairs"), "odd control list");
}

void test_check() {
    const auto contract = *bd::block_drafter_contract(std::string_view(kTarget));
    BLOCK_CHECK(contract.target_streams == 2U && contract.tap_point == strix::spec::TargetTapPoint::post_mix_stream0,
        "target streams and tap point");
    const auto config = bd::Config::from_json_text(kDrafter);
    const auto inventory = bd::inventory(config);
    auto tensors = directory(contract, config);
    const auto admitted = bd::check_block_drafter(contract, config, inventory, tensors);
    BLOCK_CHECK(admitted.admitted(), "the matching checkpoint is admitted: %s", admitted.reason().c_str());
    BLOCK_CHECK(admitted.block == 8U && admitted.group == 2U && admitted.kv_tensors == 2U && admitted.linear_tensors == 6U &&
        admitted.linear_tensors + admitted.kv_tensors + admitted.other_tensors == inventory.size(), "tensor roles");
    const auto line = bd::describe(contract, admitted);
    BLOCK_CHECK(line.find("family=dflash2") != std::string::npos && line.find("taps=[1,4]") != std::string::npos &&
        line.find("block=8") != std::string::npos && line.find("linear=f16") != std::string::npos, "describe: %s", line.c_str());
    // The embedded namespace names the same tensors.
    auto embedded = tensors;
    for (auto& tensor : embedded) tensor.name = std::string(bd::embedded_prefix) + tensor.name;
    BLOCK_CHECK(bd::check_block_drafter(contract, config, inventory, embedded).admitted(), "embedded tensor names");

    // Every difference is named; none is repaired.
    auto other = config;
    other.layers = 2U;
    BLOCK_CHECK(names(bd::check_block_drafter(contract, other, inventory, tensors), "layers 2"), "layer count");
    other = config;
    other.target_layers = {1U, 3U};
    BLOCK_CHECK(names(bd::check_block_drafter(contract, other, inventory, tensors), "tap layers [1,3]"), "tap layers");
    other = config;
    other.block = 16U;
    BLOCK_CHECK(names(bd::check_block_drafter(contract, other, inventory, tensors), "block 16"), "block rows");
    other = config;
    other.hidden = 16U;
    BLOCK_CHECK(names(bd::check_block_drafter(contract, other, inventory, tensors), "hidden 16"), "hidden width");
    other = config;
    other.vocab = 128U;
    BLOCK_CHECK(names(bd::check_block_drafter(contract, other, inventory, tensors), "vocabulary 128"), "vocabulary");
    other = config;
    other.selector_rank = 0U;
    BLOCK_CHECK(names(bd::check_block_drafter(contract, other, inventory, tensors), "not a dflash2 checkpoint"), "family");

    auto missing = tensors;
    missing.erase(missing.begin());
    BLOCK_CHECK(names(bd::check_block_drafter(contract, config, inventory, missing), "fc.weight is absent"), "absent tensor");
    auto reshaped = tensors;
    reshaped[0].extents = {8U, 8U};
    BLOCK_CHECK(names(bd::check_block_drafter(contract, config, inventory, reshaped), "fc.weight has other extents"), "extents");
    auto restored = tensors;
    for (auto& tensor : restored)
        if (bd::block_drafter_role(tensor.name) == bd::BlockDrafterRole::linear) tensor.wire_type = 8U;  // q8_0
    const auto storage = bd::check_block_drafter(contract, config, inventory, restored);
    BLOCK_CHECK(names(storage, "is q8_0, the contract stores projections as f16") && names(storage, "further tensor differences"),
        "storage class: %s", storage.reason().c_str());
    auto quantized_norm = tensors;
    for (auto& tensor : quantized_norm)
        if (tensor.name == "norm.weight") tensor.wire_type = 8U;
    BLOCK_CHECK(names(bd::check_block_drafter(contract, config, inventory, quantized_norm), "stored as floats"), "float roles");

    BLOCK_CHECK(bd::storage_wire_type("q8_0") == 8U && bd::storage_name(30U) == "bf16" && bd::storage_name(99U) == "other" &&
        !bd::storage_wire_type("nope"), "storage class table");
    BLOCK_CHECK(std::string(bd::block_drafter_route_name(bd::BlockDrafterRoute::route_unbound)) == "route-unbound" &&
        std::string(bd::block_drafter_route_name(bd::BlockDrafterRoute::no_contract)) == "no-contract", "route names");
}

void test_gguf() {
    const auto contract = *bd::block_drafter_contract(std::string_view(kTarget));
    const auto config = bd::Config::from_json_text(kDrafter);
    const auto tensors = directory(contract, config);
    const auto stem = "strix-block-drafter-" + std::to_string(static_cast<unsigned long long>(
        std::filesystem::file_time_type::clock::now().time_since_epoch().count()));
    // Bare names and the embedded namespace both read as the admitted checkpoint.
    for (const std::string& prefix : {std::string{}, std::string(bd::embedded_prefix)}) {
        const auto path = write_gguf(stem + (prefix.empty() ? "-bare.gguf" : "-embedded.gguf"), tensors, kDrafter, prefix);
        const auto file = bd::inspect_block_drafter_gguf(path, contract);
        BLOCK_CHECK(file.admission.admitted(), "GGUF checkpoint admitted: %s", file.admission.reason().c_str());
        BLOCK_CHECK(file.config.layers == 1U && file.config.block == 8U && file.admission.kv_tensors == 2U &&
            file.admission.linear_bytes != 0U && file.admission.kv_bytes != 0U, "GGUF directory");
        std::filesystem::remove(path);
    }
    // A file that differs returns its problems.
    auto wrong = tensors;
    for (auto& tensor : wrong)
        if (bd::block_drafter_role(tensor.name) == bd::BlockDrafterRole::kv) tensor.wire_type = 1U, tensor.bytes /= 2U;
    auto path = write_gguf(stem + "-kv.gguf", wrong, kDrafter);
    BLOCK_CHECK(names(bd::inspect_block_drafter_gguf(path, contract).admission, "the contract stores K/V projections as f32"),
        "GGUF storage difference");
    std::filesystem::remove(path);
    // No drafter config, and no file: errors that name the file.
    path = write_gguf(stem + "-noconfig.gguf", tensors, nullptr);
    bool threw = false;
    try { (void)bd::inspect_block_drafter_gguf(path, contract); }
    catch (const std::runtime_error& error) { threw = std::string(error.what()).find("strix.dflash.config") != std::string::npos; }
    BLOCK_CHECK(threw, "a GGUF without the drafter config is an error");
    std::filesystem::remove(path);
    threw = false;
    try { (void)bd::inspect_block_drafter_gguf(path, contract); }
    catch (const std::runtime_error& error) { threw = std::string(error.what()).find("block drafter") != std::string::npos; }
    BLOCK_CHECK(threw, "an absent file is an error");
}
}  // namespace

int main() {
    test_declarations();
    test_check();
    test_gguf();
    std::puts("block drafter contract tests: ok");
    return 0;
}

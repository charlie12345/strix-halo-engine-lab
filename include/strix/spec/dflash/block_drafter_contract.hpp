#pragma once

// Contract of a block drafter checkpoint shipped as one GGUF file, and its check against a target model's
// declaration. Home: shared (strix::spec::dflash), host, backend-neutral: no engine or device types.
//
// The target model declares what a drafter checkpoint must be in [drafter.policy.block_contract] of its model specification
// (block_drafter_contract() reads it): the drafter family, its layer count, the target tap layers and tap point, the
// storage class of the projection weights and of the K/V context projections, the block rows it runs and the
// shortlist head geometry. Nothing of one model is compiled in.
//
// The checkpoint is a GGUF file whose metadata carries the drafter's own config.json text under
// strix.dflash.config (dflash::embedded_config_key) and whose tensors are the drafter's inventory
// (dflash::inventory), by their bare names or under the strix.dflash. namespace.
//
// check_block_drafter() is the whole admission: every difference is named, none is repaired. An admitted checkpoint
// states its identity line (family, layers, taps, storage classes, block, shortlist) for the startup witness.
// Admission is a statement about the file. Whether a route can run the drafter is the route's own answer
// (BlockDrafterRoute): a route without the resident device binding declines by name and keeps its incumbent drafter.

#include "strix/model_description.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/linears.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"
#include "strix/spec/target_tap.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::spec::dflash {

inline constexpr std::string_view block_drafter_contract_identity = "block-drafter-gguf-contract-v1";

// GGUF tensor wire ids of the storage classes a contract may name (format attribution: the GGUF container's ids).
struct StorageClass {
    std::string_view name;
    std::uint32_t wire_type;
};
inline constexpr std::array<StorageClass, 9> kStorageClasses{{
    {"f32", 0U}, {"f16", 1U}, {"q4_0", 2U}, {"q8_0", 8U}, {"q4_k", 12U}, {"q5_k", 13U}, {"q6_k", 14U}, {"bf16", 30U},
    {"q5_1", 7U}}};
[[nodiscard]] constexpr std::optional<std::uint32_t> storage_wire_type(std::string_view name) noexcept {
    for (const auto& entry : kStorageClasses)
        if (entry.name == name) return entry.wire_type;
    return std::nullopt;
}
[[nodiscard]] constexpr std::string_view storage_name(std::uint32_t wire_type) noexcept {
    for (const auto& entry : kStorageClasses)
        if (entry.wire_type == wire_type) return entry.name;
    return "other";
}
[[nodiscard]] constexpr bool float_storage(std::uint32_t wire_type) noexcept {
    return wire_type == 0U || wire_type == 1U || wire_type == 30U;
}

// What the target model requires of a drafter checkpoint. No field has a usable default.
struct BlockDrafterContract {
    std::string family;                      // "dflash2"
    std::uint32_t layers = 0U;               // drafter layers
    std::uint32_t target_hidden = 0U;        // the target's hidden width (a tap row)
    std::uint32_t target_vocab = 0U;         // the target's head vocabulary
    std::uint32_t target_layers = 0U;        // the target's layer count (tap layers are below it)
    std::uint32_t target_streams = 1U;       // residual streams of the target at the tap point
    std::vector<std::uint32_t> tap_layers;   // in the plane's concatenation order
    TargetTapPoint tap_point = TargetTapPoint::adapter_plane;
    std::string linear_storage;              // q, o, gate, up, down and the tap projection
    std::string kv_storage;                  // the K / V context projections
    std::vector<std::uint32_t> block_rows;   // block sizes the drafter may run, ascending (anchor included)
    shortlist::Geometry shortlist{};         // static rows, control ranges, dynamic rows over target_vocab

    [[nodiscard]] TargetTapContract taps() const {
        return {tap_point, target_hidden, target_streams, tap_layers};
    }
};

// Throws std::invalid_argument naming what a declared contract leaves unset or contradicts.
inline void validate(const BlockDrafterContract& contract) {
    if (contract.family.empty() || contract.layers == 0U || contract.tap_layers.empty() || contract.block_rows.empty() ||
        contract.target_hidden == 0U || contract.target_vocab == 0U || contract.target_layers == 0U ||
        contract.target_streams == 0U || !contract.shortlist.valid())
        throw std::invalid_argument("drafter.policy.block_contract: unset layers, taps, block rows, target dimensions or shortlist geometry");
    if (!storage_wire_type(contract.linear_storage) || !storage_wire_type(contract.kv_storage))
        throw std::invalid_argument("drafter.policy.block_contract: unknown storage class");
    for (const auto layer : contract.tap_layers)
        if (layer >= contract.target_layers)
            throw std::invalid_argument("drafter.policy.block_contract: tap layer past the target's layers");
    for (std::size_t i = 0; i < contract.block_rows.size(); ++i)
        if (contract.block_rows[i] < 2U || (i != 0U && contract.block_rows[i] <= contract.block_rows[i - 1U]))
            throw std::invalid_argument("drafter.policy.block_contract: block_rows must be ascending and at least 2");
}

namespace detail {
[[nodiscard]] inline std::uint32_t contract_count(const model_description::Value::Table& table, std::string_view key) {
    if (const auto it = table.find(key); it != table.end())
        if (const auto* value = std::get_if<std::int64_t>(&it->second.data); value && *value >= 0 && *value <= 0x7fffffffLL)
            return static_cast<std::uint32_t>(*value);
    throw std::invalid_argument("drafter.policy.block_contract: missing or invalid field " + std::string(key));
}
[[nodiscard]] inline const std::string& contract_text(const model_description::Value::Table& table, std::string_view key) {
    if (const auto it = table.find(key); it != table.end())
        if (const auto* value = std::get_if<std::string>(&it->second.data)) return *value;
    throw std::invalid_argument("drafter.policy.block_contract: missing or invalid field " + std::string(key));
}
[[nodiscard]] inline std::vector<std::uint32_t> contract_list(const model_description::Value::Table& table,
    std::string_view key) {
    const auto it = table.find(key);
    const auto* array = it != table.end() ? std::get_if<model_description::Value::Array>(&it->second.data) : nullptr;
    if (array == nullptr) throw std::invalid_argument("drafter.policy.block_contract: missing or invalid field " + std::string(key));
    std::vector<std::uint32_t> out;
    for (const auto& element : *array) {
        const auto* value = std::get_if<std::int64_t>(&element.data);
        if (value == nullptr || *value < 0 || *value > 0x7fffffffLL)
            throw std::invalid_argument("drafter.policy.block_contract: " + std::string(key) + " holds non-negative integers");
        out.push_back(static_cast<std::uint32_t>(*value));
    }
    return out;
}
[[nodiscard]] inline std::uint32_t model_count(const model_description::ModelDescription& model, std::string_view path) {
    const auto* value = model.find(path);
    const auto* whole = value != nullptr ? std::get_if<std::int64_t>(&value->data) : nullptr;
    if (whole == nullptr || *whole <= 0 || *whole > 0x7fffffffLL)
        throw std::invalid_argument("model specification: missing or invalid " + std::string(path));
    return static_cast<std::uint32_t>(*whole);
}
}  // namespace detail

// [drafter.policy.block_contract] of a model specification, with the target's own dimensions ([dims], [hc]); nullopt when the model
// declares no block drafter contract. Throws std::invalid_argument naming a malformed field.
[[nodiscard]] inline std::optional<BlockDrafterContract> block_drafter_contract(
    const model_description::ModelDescription& model) {
    const auto* value = model.find("drafter.policy.block_contract");
    if (value == nullptr) return std::nullopt;
    const auto* row = std::get_if<model_description::Value::Table>(&value->data);
    if (row == nullptr) throw std::invalid_argument("drafter.policy.block_contract is not a table");
    BlockDrafterContract contract;
    contract.family = detail::contract_text(*row, "family");
    contract.layers = detail::contract_count(*row, "layers");
    contract.target_hidden = detail::model_count(model, "dims.hidden");
    contract.target_vocab = detail::model_count(model, "dims.vocab");
    contract.target_layers = detail::model_count(model, "dims.layers");
    if (const auto* streams = model.find("hc.count"); streams != nullptr)
        contract.target_streams = detail::model_count(model, "hc.count");
    contract.tap_layers = detail::contract_list(*row, "tap_layers");
    const auto& point = detail::contract_text(*row, "tap_point");
    if (point == "post_mix_stream0") contract.tap_point = TargetTapPoint::post_mix_stream0;
    else if (point == "adapter_plane") contract.tap_point = TargetTapPoint::adapter_plane;
    else throw std::invalid_argument("drafter.policy.block_contract: unknown tap_point " + point);
    contract.linear_storage = detail::contract_text(*row, "linear_storage");
    contract.kv_storage = detail::contract_text(*row, "kv_storage");
    contract.block_rows = detail::contract_list(*row, "block_rows");
    contract.shortlist.vocab = contract.target_vocab;
    contract.shortlist.static_rows = detail::contract_count(*row, "shortlist_static_rows");
    contract.shortlist.dynamic_rows = detail::contract_count(*row, "shortlist_dynamic_rows");
    const auto control = detail::contract_list(*row, "shortlist_control");
    if (control.size() % 2U != 0U || control.size() / 2U > shortlist::kMaxControlRanges)
        throw std::invalid_argument("drafter.policy.block_contract: shortlist_control is up to four [begin, end) pairs");
    for (std::size_t i = 0; i < control.size(); i += 2U)
        contract.shortlist.control[contract.shortlist.control_ranges++] = {control[i], control[i + 1U]};
    validate(contract);
    return contract;
}
[[nodiscard]] inline std::optional<BlockDrafterContract> block_drafter_contract(std::string_view declaration) {
    if (declaration.empty()) return std::nullopt;
    return block_drafter_contract(model_description::parse(declaration));
}

// The same contract from a model's generated constants (include/strix/model_data/<ident>.hpp: [drafter.policy.block_contract], [dims]
// and the target's residual streams): STRIX_MODEL_BLOCK_DRAFTER_CONTRACT(strix::model_data::<ident>, streams) is what
// an engine binds; every model binds it the same way.
struct BlockDrafterContractData {
    std::string_view family, tap_point, linear_storage, kv_storage;
    std::int64_t layers, target_hidden, target_vocab, target_layers, target_streams;
    std::int64_t shortlist_static_rows, shortlist_dynamic_rows;
    std::span<const std::int64_t> tap_layers, block_rows, shortlist_control;
};
[[nodiscard]] inline BlockDrafterContract block_drafter_contract(const BlockDrafterContractData& data) {
    const auto count = [](std::int64_t value) {
        if (value < 0 || value > 0x7fffffffLL) throw std::invalid_argument("drafter.policy.block_contract: field out of range");
        return static_cast<std::uint32_t>(value);
    };
    BlockDrafterContract contract;
    contract.family = data.family;
    contract.layers = count(data.layers);
    contract.target_hidden = count(data.target_hidden);
    contract.target_vocab = count(data.target_vocab);
    contract.target_layers = count(data.target_layers);
    contract.target_streams = count(data.target_streams);
    for (const auto layer : data.tap_layers) contract.tap_layers.push_back(count(layer));
    if (data.tap_point == "post_mix_stream0") contract.tap_point = TargetTapPoint::post_mix_stream0;
    else if (data.tap_point == "adapter_plane") contract.tap_point = TargetTapPoint::adapter_plane;
    else throw std::invalid_argument("drafter.policy.block_contract: unknown tap_point " + std::string(data.tap_point));
    contract.linear_storage = data.linear_storage;
    contract.kv_storage = data.kv_storage;
    for (const auto rows : data.block_rows) contract.block_rows.push_back(count(rows));
    contract.shortlist.vocab = contract.target_vocab;
    contract.shortlist.static_rows = count(data.shortlist_static_rows);
    contract.shortlist.dynamic_rows = count(data.shortlist_dynamic_rows);
    if (data.shortlist_control.size() % 2U != 0U || data.shortlist_control.size() / 2U > shortlist::kMaxControlRanges)
        throw std::invalid_argument("drafter.policy.block_contract: shortlist_control is up to four [begin, end) pairs");
    for (std::size_t i = 0; i < data.shortlist_control.size(); i += 2U)
        contract.shortlist.control[contract.shortlist.control_ranges++] =
            {count(data.shortlist_control[i]), count(data.shortlist_control[i + 1U])};
    validate(contract);
    return contract;
}
#define STRIX_MODEL_BLOCK_DRAFTER_CONTRACT(MODEL, STREAMS)                                                             \
    ::strix::spec::dflash::block_drafter_contract(::strix::spec::dflash::BlockDrafterContractData{                     \
        MODEL::drafter::policy::block_contract::family, MODEL::drafter::policy::block_contract::tap_point, MODEL::drafter::policy::block_contract::linear_storage,        \
        MODEL::drafter::policy::block_contract::kv_storage, MODEL::drafter::policy::block_contract::layers, MODEL::dims::hidden, MODEL::dims::vocab,     \
        MODEL::dims::layers, STREAMS, MODEL::drafter::policy::block_contract::shortlist_static_rows,                                    \
        MODEL::drafter::policy::block_contract::shortlist_dynamic_rows, MODEL::drafter::policy::block_contract::tap_layers,                              \
        MODEL::drafter::policy::block_contract::block_rows, MODEL::drafter::policy::block_contract::shortlist_control})

// One tensor of the checkpoint as the container states it (row-major extents).
struct BlockDrafterTensor {
    std::string name;
    std::uint32_t wire_type = 0U;
    std::vector<std::uint64_t> extents;
    std::uint64_t bytes = 0U;
};

struct BlockDrafterAdmission {
    std::vector<std::string> problems;  // empty: admitted
    std::uint32_t block = 0U;           // the checkpoint's block rows
    std::uint32_t group = 0U;           // heads / kv_heads of the drafter
    std::uint64_t linear_bytes = 0U, kv_bytes = 0U, other_bytes = 0U;
    std::uint32_t linear_tensors = 0U, kv_tensors = 0U, other_tensors = 0U;

    [[nodiscard]] bool admitted() const noexcept { return problems.empty(); }
    [[nodiscard]] std::string reason() const {
        std::string out;
        for (const auto& problem : problems) out += (out.empty() ? "" : "; ") + problem;
        return out;
    }
};

// The role of an inventory tensor under the contract's storage classes.
enum class BlockDrafterRole : std::uint8_t { linear, kv, other };
[[nodiscard]] inline BlockDrafterRole block_drafter_role(std::string_view name) {
    if (name == "fc.weight") return BlockDrafterRole::linear;
    const auto ends = [&](LayerLinear role) {
        return name.starts_with("layers.") && name.ends_with(kLayerLinearNames[static_cast<std::size_t>(role)]);
    };
    if (ends(LayerLinear::k) || ends(LayerLinear::v)) return BlockDrafterRole::kv;
    for (const auto role : {LayerLinear::q, LayerLinear::o, LayerLinear::gate, LayerLinear::up, LayerLinear::down})
        if (ends(role)) return BlockDrafterRole::linear;
    return BlockDrafterRole::other;
}

// The check. `inventory` is dflash::inventory(config): every tensor the forward reads, name -> extents.
[[nodiscard]] inline BlockDrafterAdmission check_block_drafter(const BlockDrafterContract& contract, const Config& config,
    std::span<const std::pair<std::string, std::vector<std::uint64_t>>> inventory,
    std::span<const BlockDrafterTensor> tensors) {
    BlockDrafterAdmission out;
    const auto problem = [&](std::string text) { out.problems.push_back(std::move(text)); };
    const auto list = [](std::span<const std::uint32_t> values) {
        std::string text = "[";
        for (std::size_t i = 0; i < values.size(); ++i) text += (i ? "," : "") + std::to_string(values[i]);
        return text + "]";
    };
    out.block = config.block;
    out.group = config.kv_heads != 0U ? config.heads / config.kv_heads : 0U;
    if (config.layers != contract.layers)
        problem("layers " + std::to_string(config.layers) + ", the target declares " + std::to_string(contract.layers));
    if (config.hidden != contract.target_hidden)
        problem("hidden " + std::to_string(config.hidden) + ", the target's taps are " +
                std::to_string(contract.target_hidden) + " wide");
    if (config.vocab != contract.target_vocab)
        problem("vocabulary " + std::to_string(config.vocab) + ", the target's head has " +
                std::to_string(contract.target_vocab));
    if (config.target_layers != contract.tap_layers)
        problem("tap layers " + list(config.target_layers) + ", the target declares " + list(contract.tap_layers));
    if (std::find(contract.block_rows.begin(), contract.block_rows.end(), config.block) == contract.block_rows.end())
        problem("block " + std::to_string(config.block) + " is not one of the declared block rows " +
                list(contract.block_rows));
    if (contract.family == "dflash2" && (config.conv_taps == 0U || config.selector_rank == 0U))
        problem("not a dflash2 checkpoint (no grouped convolution or no candidate selector)");
    const auto linear_type = storage_wire_type(contract.linear_storage);
    const auto kv_type = storage_wire_type(contract.kv_storage);
    if (!linear_type || !kv_type) problem("the contract names an unknown storage class");
    std::size_t reported = 0;
    const auto tensor_problem = [&](std::string text) {
        // A wholly different file would name every tensor: the first few are enough to act on.
        if (reported++ < 4U) problem(std::move(text));
    };
    for (const auto& [name, extents] : inventory) {
        const auto found = std::find_if(tensors.begin(), tensors.end(), [&](const BlockDrafterTensor& tensor) {
            return tensor.name == name ||
                   (tensor.name.size() == embedded_prefix.size() + name.size() && tensor.name.starts_with(embedded_prefix) &&
                    tensor.name.ends_with(name));
        });
        if (found == tensors.end()) {
            tensor_problem("tensor " + name + " is absent");
            continue;
        }
        if (found->extents != extents) tensor_problem("tensor " + name + " has other extents");
        switch (block_drafter_role(name)) {
            case BlockDrafterRole::linear:
                ++out.linear_tensors;
                out.linear_bytes += found->bytes;
                if (linear_type && found->wire_type != *linear_type)
                    tensor_problem("tensor " + name + " is " + std::string(storage_name(found->wire_type)) +
                                   ", the contract stores projections as " + contract.linear_storage);
                break;
            case BlockDrafterRole::kv:
                ++out.kv_tensors;
                out.kv_bytes += found->bytes;
                if (kv_type && found->wire_type != *kv_type)
                    tensor_problem("tensor " + name + " is " + std::string(storage_name(found->wire_type)) +
                                   ", the contract stores K/V projections as " + contract.kv_storage);
                break;
            case BlockDrafterRole::other:
                ++out.other_tensors;
                out.other_bytes += found->bytes;
                if (!float_storage(found->wire_type))
                    tensor_problem("tensor " + name + " is " + std::string(storage_name(found->wire_type)) +
                                   ", norms, kernels and codebooks are stored as floats");
                break;
        }
    }
    if (reported > 4U) problem(std::to_string(reported - 4U) + " further tensor differences");
    return out;
}

// One line for the startup witness: what an admitted checkpoint is.
[[nodiscard]] inline std::string describe(const BlockDrafterContract& contract, const BlockDrafterAdmission& admission) {
    std::string taps;
    for (std::size_t i = 0; i < contract.tap_layers.size(); ++i)
        taps += (i ? "," : "") + std::to_string(contract.tap_layers[i]);
    return "contract=" + std::string(block_drafter_contract_identity) + " family=" + contract.family + " layers=" +
           std::to_string(contract.layers) + " taps=[" + taps + "] tap_point=" +
           (contract.tap_point == TargetTapPoint::post_mix_stream0 ? "post_mix_stream0" : "adapter_plane") +
           " linear=" + contract.linear_storage + " kv=" + contract.kv_storage + " block=" +
           std::to_string(admission.block) + " group=" + std::to_string(admission.group) + " shortlist=" +
           std::to_string(contract.shortlist.static_rows) + "+" + std::to_string(contract.shortlist.control_rows()) +
           "+" + std::to_string(contract.shortlist.dynamic_rows) + " bytes=" +
           std::to_string(admission.linear_bytes + admission.kv_bytes + admission.other_bytes);
}

// Whether a decode route can run an admitted block drafter, and why not.
enum class BlockDrafterRoute : std::uint8_t {
    off,            // no checkpoint named
    refused,        // the checkpoint fails the contract (startup error for an explicit file)
    no_contract,    // the target model declares no [drafter.policy.block_contract]
    route_unbound,  // admitted file; this route has no resident block drafter binding (its incumbent drafter runs)
    bound,          // admitted file on a route that runs it
};
[[nodiscard]] constexpr const char* block_drafter_route_name(BlockDrafterRoute route) noexcept {
    switch (route) {
        case BlockDrafterRoute::off: return "off";
        case BlockDrafterRoute::refused: return "refused";
        case BlockDrafterRoute::no_contract: return "no-contract";
        case BlockDrafterRoute::route_unbound: return "route-unbound";
        case BlockDrafterRoute::bound: return "bound";
    }
    return "off";
}

// A GGUF drafter checkpoint read against a contract (src/spec/dflash/block_drafter_gguf.cpp): the header and the
// tensor directory only, no payload. Throws std::runtime_error when the file cannot be read as GGUF or carries no
// drafter config; a file that reads but differs from the contract returns its problems.
struct BlockDrafterFile {
    Config config;
    BlockDrafterAdmission admission;
};
[[nodiscard]] BlockDrafterFile inspect_block_drafter_gguf(const std::filesystem::path& path,
    const BlockDrafterContract& contract);

}  // namespace strix::spec::dflash

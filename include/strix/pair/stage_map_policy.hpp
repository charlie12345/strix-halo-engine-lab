#pragma once

#include "strix/model_description.hpp"
#include "strix/pair/stage_map.hpp"

#include <cmath>
#include <limits>
#include <optional>

namespace strix::pair {

struct StageMapPolicy {
    std::uint32_t virtual_stages;
    std::uint32_t min_layers;
    std::uint64_t max_windows;
    std::vector<double> layer_ms_per_row;

    // Replace only the row cost. The causal-pair, seam and tail prices keep their existing sources.
    void apply_layer_costs(StageCostModel& costs) const {
        if (layer_ms_per_row.size() != costs.layers.size())
            throw std::invalid_argument("pair stage policy: wrong number of layer costs");
        for (std::size_t layer = 0; layer < layer_ms_per_row.size(); ++layer)
            costs.layers[layer].ms_per_row = layer_ms_per_row[layer];
    }
};

[[nodiscard]] inline std::optional<StageMapPolicy> read_stage_map_policy(
    const model_description::ModelDescription& description, std::size_t layers) {
    const auto* section = description.find("multi_device.prefill_stage_map");
    if (!section) return std::nullopt;
    const auto* table = std::get_if<model_description::Value::Table>(&section->data);
    if (!table) throw std::invalid_argument("pair stage policy: prefill_stage_map must be a table");

    const auto positive_integer = [&](std::string_view key, std::uint64_t limit) {
        const auto entry = table->find(key);
        const auto* value = entry == table->end() ? nullptr : std::get_if<std::int64_t>(&entry->second.data);
        if (!value || *value <= 0 || static_cast<std::uint64_t>(*value) > limit)
            throw std::invalid_argument("pair stage policy: invalid " + std::string(key));
        return static_cast<std::uint64_t>(*value);
    };

    StageMapPolicy policy{
        static_cast<std::uint32_t>(positive_integer("virtual_stages", std::numeric_limits<std::uint32_t>::max())),
        static_cast<std::uint32_t>(positive_integer("min_layers", std::numeric_limits<std::uint32_t>::max())),
        positive_integer("max_windows", std::numeric_limits<std::uint64_t>::max()),
        {},
    };
    const auto costs = table->find("layer_ms_per_row");
    const auto* values = costs == table->end() ? nullptr : std::get_if<model_description::Value::Array>(&costs->second.data);
    if (!values || values->size() != layers)
        throw std::invalid_argument("pair stage policy: layer_ms_per_row needs one cost per model layer");

    policy.layer_ms_per_row.reserve(layers);
    for (const auto& value : *values) {
        double cost = 0.0;
        if (const auto* real = std::get_if<double>(&value.data)) cost = *real;
        if (const auto* integer = std::get_if<std::int64_t>(&value.data)) cost = static_cast<double>(*integer);
        if (!std::isfinite(cost) || cost <= 0.0)
            throw std::invalid_argument("pair stage policy: layer_ms_per_row costs must be finite and positive");
        policy.layer_ms_per_row.push_back(cost);
    }
    return policy;
}

} // namespace strix::pair

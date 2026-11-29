#pragma once

// LoopPlan: the run-time layer schedule of a looped (recurrent-depth) model, built from the [loop] section of its
// model specification. One loop range [first, end) runs `passes` times between an unlooped prelude and coda:
//
//   0 .. first-1, (first .. end-1) * passes, end .. layers-1
//
// Weight identity is physical (LayerVisit::physical_layer); persistent state identity is the visit slot
// (state_slot), which depends on the KV / recurrent-state policy. The compile-time core::LoopedLayers delegates every
// index rule here, so a native loop (Inkling 2 Mini: 6..17 x3) and a run-time loop share one definition.
//
// LoopSpec is the model data ([loop] keys, see docs/engine/loop-and-quality.md); LoopPlan is the resolved plan for
// one depth. Header-only and host-only: no HIP/CUDA types.
#include "strix/model_description.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::core {

struct LayerVisit {
    unsigned physical_layer;
    unsigned pass;
    unsigned logical_layer;
};

// KV rows of the looped range: one row set per pass (native loops), or the pass-0 rows shared by every later pass.
enum class LoopKv : std::uint8_t { per_pass, shared_first };
// Recurrent (GDN / KDA) state of the looped range: one state per pass, pass 0 owns it and later passes read a
// snapshot that is restored after the token, or only pass 0 carries recurrent state.
enum class LoopState : std::uint8_t { per_pass, snapshot_restore, pass0_only };
// Exit rule after the last pass: the last pass's hidden state, or h_N + omega * (h_N - h_{N-1}) with RMS match.
enum class LoopExit : std::uint8_t { fixed, extrapolate };

[[nodiscard]] constexpr std::string_view loop_kv_name(LoopKv kv) {
    return kv == LoopKv::per_pass ? "per_pass" : "shared_first";
}
[[nodiscard]] constexpr std::string_view loop_state_name(LoopState state) {
    switch (state) {
    case LoopState::per_pass: return "per_pass";
    case LoopState::snapshot_restore: return "snapshot_restore";
    case LoopState::pass0_only: return "pass0_only";
    }
    return "per_pass";
}
[[nodiscard]] constexpr std::string_view loop_exit_name(LoopExit rule) {
    return rule == LoopExit::fixed ? "fixed" : "extrapolate";
}

struct LoopPlan {
    unsigned layers = 0;   // physical layers of the trunk
    unsigned first = 0;    // first looped physical layer
    unsigned end = 0;      // one past the last looped physical layer
    unsigned passes = 1;   // passes over [first, end)
    LoopKv kv = LoopKv::per_pass;
    LoopState state = LoopState::per_pass;
    LoopExit exit = LoopExit::fixed;
    double omega = 0.0;    // extrapolate only

    // An unlooped plan of `count` layers (one pass, empty range): the stock schedule.
    [[nodiscard]] static constexpr LoopPlan flat(unsigned count) { return {count, 0, 0, 1}; }

    [[nodiscard]] constexpr bool looped() const { return end > first && passes > 1; }
    [[nodiscard]] constexpr bool valid() const {
        if (layers == 0 || passes == 0) return false;
        if (end == first) return passes == 1;
        return first < end && end <= layers &&
               std::uint64_t{end - first} * passes + layers - (end - first) <= std::numeric_limits<unsigned>::max();
    }
    [[nodiscard]] constexpr unsigned core_width() const { return end - first; }
    [[nodiscard]] constexpr unsigned core_end_visit() const { return first + passes * core_width(); }
    [[nodiscard]] constexpr unsigned visits() const { return core_end_visit() + layers - end; }
    [[nodiscard]] constexpr bool is_core(unsigned layer) const { return layer >= first && layer < end; }

    // The visit at execution position `ordinal` (0 <= ordinal < visits()).
    [[nodiscard]] constexpr LayerVisit visit(unsigned ordinal) const {
        if (ordinal >= visits()) throw std::out_of_range("invalid loop visit ordinal");
        unsigned layer = ordinal;
        unsigned pass = 0;
        if (ordinal >= core_end_visit()) {
            layer = end + ordinal - core_end_visit();
        } else if (ordinal >= first) {
            layer = first + (ordinal - first) % core_width();
            pass = (ordinal - first) / core_width();
        }
        return {layer, pass, ordinal};
    }

    // Persistent state slots of the plan: one per visit with per-pass KV, one per physical layer when every later
    // pass shares the pass-0 rows.
    [[nodiscard]] constexpr unsigned state_slots() const {
        return kv == LoopKv::per_pass ? visits() : layers;
    }
    // Slot of (layer, pass): visit order with per-pass KV, the physical layer with shared_first.
    [[nodiscard]] constexpr unsigned state_slot(unsigned layer, unsigned pass) const {
        if (layer >= layers || pass >= (is_core(layer) ? passes : 1U))
            throw std::out_of_range("invalid looped layer/pass");
        if (kv == LoopKv::shared_first) return layer;
        if (is_core(layer)) return layer + pass * core_width();
        return layer < first ? layer : layer + (passes - 1U) * core_width();
    }

    // A family-supplied physical/pass/logical tuple names a visit of this plan.
    [[nodiscard]] constexpr bool valid_visit(LayerVisit v) const {
        if (v.logical_layer >= visits()) return false;
        const LayerVisit expected = visit(v.logical_layer);
        return expected.physical_layer == v.physical_layer && expected.pass == v.pass;
    }

    [[nodiscard]] std::vector<LayerVisit> schedule() const {
        std::vector<LayerVisit> plan;
        plan.reserve(visits());
        for (unsigned ordinal = 0; ordinal < visits(); ++ordinal) plan.push_back(visit(ordinal));
        return plan;
    }

    // The same plan in the [schedule] order syntax of graph::ModelDecl ("0..5, (6..17)*3, 18..23").
    [[nodiscard]] std::string order() const {
        std::string out;
        const auto span = [&out](unsigned a, unsigned b) {
            if (!out.empty()) out += ", ";
            out += std::to_string(a) + ".." + std::to_string(b);
        };
        if (!looped()) { span(0, layers - 1U); return out; }
        if (first > 0) span(0, first - 1U);
        if (!out.empty()) out += ", ";
        out += "(" + std::to_string(first) + ".." + std::to_string(end - 1U) + ")*" + std::to_string(passes);
        if (end < layers) span(end, layers - 1U);
        return out;
    }
};

// The [loop] section of a model specification (data only). Absent: the model cannot loop.
struct LoopSpec {
    bool declared = false;
    unsigned layers = 0;           // dims.layers
    unsigned first = 0, last = 0;  // inclusive physical range
    unsigned passes_native = 1;    // depth the checkpoint was trained with (1: stock model)
    unsigned passes_max = 1;       // largest selectable depth
    unsigned passes_default = 1;   // depth of `--loop auto` under the quality profile
    LoopKv kv = LoopKv::per_pass;
    LoopState state = LoopState::per_pass;
    LoopExit exit = LoopExit::fixed;
    double omega = 0.0;
    std::string adapter;                   // [loop.adapter] file: sidecar beside the checkpoint (empty: none)
    std::string drafter;                   // [loop.drafter] file (empty: the stock drafter)
    std::vector<unsigned> drafter_passes;  // depths the loop drafter is calibrated for

    [[nodiscard]] LoopPlan plan(unsigned passes) const {
        if (!declared) {
            if (passes != 1) throw std::invalid_argument("the model declares no [loop] section");
            return LoopPlan::flat(layers);
        }
        if (passes == 0 || passes > passes_max)
            throw std::invalid_argument("loop depth " + std::to_string(passes) + " is outside 1.." +
                                        std::to_string(passes_max) + " (loop.passes_max)");
        LoopPlan p{layers, first, last + 1U, passes, kv, state, exit, omega};
        if (passes == 1) p = LoopPlan::flat(layers);
        return p;
    }
    [[nodiscard]] LoopPlan native() const { return plan(declared ? passes_native : 1U); }
    [[nodiscard]] bool drafter_covers(unsigned passes) const {
        for (const unsigned p : drafter_passes) if (p == passes) return true;
        return false;
    }
};

namespace loop_detail {
using model_description::Value;

[[noreturn]] inline void bad(std::string_view key, std::string_view why) {
    throw std::invalid_argument("loop." + std::string(key) + ": " + std::string(why));
}
inline unsigned count(const Value::Table& t, std::string_view key, bool required, unsigned fallback, unsigned min = 0) {
    const auto it = t.find(key);
    if (it == t.end()) {
        if (required) bad(key, "required");
        return fallback;
    }
    const auto* n = std::get_if<std::int64_t>(&it->second.data);
    if (!n || *n < static_cast<std::int64_t>(min) || *n > 1'000'000) bad(key, "must be an integer >= " + std::to_string(min));
    return static_cast<unsigned>(*n);
}
inline std::string word(const Value::Table& t, std::string_view key, std::string_view fallback) {
    const auto it = t.find(key);
    if (it == t.end()) return std::string(fallback);
    const auto* s = std::get_if<std::string>(&it->second.data);
    if (!s || s->empty()) bad(key, "must be a nonempty string");
    return *s;
}
inline std::string file(const Value::Table& t, std::string_view key) {
    const auto name = word(t, "file", "");
    if (name.empty()) bad(std::string(key) + ".file", "required");
    if (name.find_first_of("/\\") != std::string::npos || name == "." || name == "..")
        bad(std::string(key) + ".file", "is a file name beside the checkpoint");
    return name;
}
}  // namespace loop_detail

// Parses and validates a [loop] table for a trunk of `layers` physical layers (std::invalid_argument naming the key).
[[nodiscard]] inline LoopSpec parse_loop_spec(const model_description::Value::Table& t, unsigned layers) {
    using namespace loop_detail;
    for (const auto& [key, value] : t) {
        static constexpr std::string_view known[] = {"first", "last", "passes_native", "passes_max", "passes_default",
            "kv", "gdn_state", "exit_rule", "omega", "adapter", "drafter"};
        bool ok = false;
        for (const auto k : known) ok |= key == k;
        if (!ok) bad(key, "unknown field");
        (void)value;
    }
    LoopSpec s;
    s.declared = true;
    s.layers = layers;
    s.first = count(t, "first", true, 0);
    s.last = count(t, "last", true, 0);
    if (s.last < s.first || s.last >= layers) bad("last", "range must satisfy first <= last < dims.layers");
    s.passes_native = count(t, "passes_native", false, 1, 1);
    s.passes_max = count(t, "passes_max", true, 1, 1);
    s.passes_default = count(t, "passes_default", false, s.passes_native, 1);
    if (s.passes_native > s.passes_max) bad("passes_native", "exceeds passes_max");
    if (s.passes_default > s.passes_max) bad("passes_default", "exceeds passes_max");
    if (s.passes_max > 64) bad("passes_max", "at most 64");
    const auto kv_word = word(t, "kv", "per_pass");
    if (kv_word == "per_pass") s.kv = LoopKv::per_pass;
    else if (kv_word == "shared_first") s.kv = LoopKv::shared_first;
    else bad("kv", "must be per_pass or shared_first");
    const auto state_word = word(t, "gdn_state", "per_pass");
    if (state_word == "per_pass") s.state = LoopState::per_pass;
    else if (state_word == "snapshot_restore") s.state = LoopState::snapshot_restore;
    else if (state_word == "pass0_only") s.state = LoopState::pass0_only;
    else bad("gdn_state", "must be per_pass, snapshot_restore or pass0_only");
    if (s.kv == LoopKv::per_pass && s.state != LoopState::per_pass)
        bad("gdn_state", "per_pass KV keeps per_pass recurrent state");
    const auto exit_word = word(t, "exit_rule", "fixed");
    if (exit_word == "fixed") s.exit = LoopExit::fixed;
    else if (exit_word == "extrapolate") s.exit = LoopExit::extrapolate;
    else bad("exit_rule", "must be fixed or extrapolate");
    if (const auto it = t.find("omega"); it != t.end()) {
        if (s.exit != LoopExit::extrapolate) bad("omega", "applies to exit_rule = \"extrapolate\" only");
        if (const auto* d = std::get_if<double>(&it->second.data)) s.omega = *d;
        else if (const auto* n = std::get_if<std::int64_t>(&it->second.data)) s.omega = static_cast<double>(*n);
        else bad("omega", "must be a number");
        if (!(s.omega >= 0.0 && s.omega <= 1.0)) bad("omega", "must be within [0, 1]");
    } else if (s.exit == LoopExit::extrapolate) {
        bad("omega", "required with exit_rule = \"extrapolate\"");
    }
    if (const auto it = t.find("adapter"); it != t.end()) {
        const auto* sub = std::get_if<Value::Table>(&it->second.data);
        if (!sub) bad("adapter", "must be a table");
        for (const auto& [key, value] : *sub) { if (key != "file") bad("adapter." + key, "unknown field"); (void)value; }
        s.adapter = file(*sub, "adapter");
    }
    if (const auto it = t.find("drafter"); it != t.end()) {
        const auto* sub = std::get_if<Value::Table>(&it->second.data);
        if (!sub) bad("drafter", "must be a table");
        for (const auto& [key, value] : *sub) {
            if (key != "file" && key != "passes") bad("drafter." + key, "unknown field");
            (void)value;
        }
        s.drafter = file(*sub, "drafter");
        const auto p = sub->find("passes");
        const auto* list = p == sub->end() ? nullptr : std::get_if<Value::Array>(&p->second.data);
        if (!list || list->empty()) bad("drafter.passes", "must be a nonempty array of depths");
        for (const auto& item : *list) {
            const auto* n = std::get_if<std::int64_t>(&item.data);
            if (!n || *n < 1 || *n > static_cast<std::int64_t>(s.passes_max)) bad("drafter.passes", "depth outside 1..passes_max");
            s.drafter_passes.push_back(static_cast<unsigned>(*n));
        }
    }
    (void)s.native();  // validates the range against the layer count
    return s;
}

// The [loop] section of a model description; an undeclared spec when absent. `dims.layers` is required with [loop].
[[nodiscard]] inline LoopSpec loop_spec(const model_description::ModelDescription& description) {
    using model_description::Value;
    LoopSpec none;
    if (const auto* layers = description.find("dims.layers"))
        if (const auto* n = std::get_if<std::int64_t>(&layers->data); n && *n > 0 && *n < 1'000'000)
            none.layers = static_cast<unsigned>(*n);
    const auto* loop = description.find("loop");
    if (!loop) return none;
    const auto* t = std::get_if<Value::Table>(&loop->data);
    if (!t) throw std::invalid_argument("loop must be a table");
    if (none.layers == 0) throw std::invalid_argument("dims.layers: required with [loop]");
    return parse_loop_spec(*t, none.layers);
}

}  // namespace strix::core

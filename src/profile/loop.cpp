#include "strix/profile/loop.hpp"
#include "strix/profile/model_preset.hpp"

#include <cstdlib>

#include <stdexcept>
#include <string>

namespace strix::profile::loop {

serve::Json Decision::json() const {
    serve::Json out = serve::Json::Object{{"value", value.word}, {"origin", lever::value_origin_name(value.origin)},
        {"passes", static_cast<std::uint64_t>(passes)}, {"native", static_cast<std::uint64_t>(native)},
        {"reason", reason}};
    if (plan.looped()) {
        out.set("order", plan.order());
        out.set("kv", core::loop_kv_name(plan.kv));
        out.set("gdn_state", core::loop_state_name(plan.state));
        out.set("exit_rule", core::loop_exit_name(plan.exit));
    }
    return out;
}

Decision resolve(const core::LoopSpec& spec, Name tier, const char* option, const char* env,
                 std::string_view profile_cell) {
    // The preset cell belongs to the quality profile only; another tier never reads it.
    Decision d;
    // Under the quality profile an absent cell is "auto" (the model's passes_default).
    const std::string_view cell = tier != Name::quality ? std::string_view{} : profile_cell.empty() ? "auto" : profile_cell;
    d.value = lever::resolve_value(kLever, option, env, cell);
    d.native = spec.declared ? spec.passes_native : 1U;
    if (d.value.numeric) {
        if (!spec.declared && d.value.number != 1U)
            throw std::invalid_argument(std::string(kOption) + " " + d.value.word +
                                        ": the model declares no [loop] section (only off or 1)");
        d.passes = static_cast<unsigned>(d.value.number);
        d.reason = "explicit depth";
    } else if (d.value.word == "auto" && tier == Name::quality && spec.declared) {
        d.passes = spec.passes_default;
        d.reason = "quality profile: loop.passes_default";
    } else {
        d.passes = d.native;
        d.reason = d.value.word == "auto" ? (spec.declared ? "auto outside the quality profile: native depth"
                                                           : "auto: the model declares no [loop] section")
                                          : "off: native depth";
    }
    if (spec.declared && !spec.adapter.empty() && d.passes != d.native && d.passes > 1U) d.reason += " (loop adapter)";
    d.plan = spec.plan(d.passes);   // range and passes_max checks
    return d;
}

Decision resolve(const model_description::ModelDescription& description, Name tier, const char* option,
                 const char* env, std::string_view profile_cell) {
    return resolve(core::loop_spec(description), tier, option, env, profile_cell);
}

Decision from_environment(const core::LoopSpec& spec, Name tier, std::string_view profile_cell) {
    const char* raw = envcfg::lookup_unrecorded(kEnv);
    Decision d = resolve(spec, tier, nullptr, raw, profile_cell);
    envcfg::record(kEnv, raw != nullptr && *raw != '\0' ? raw : nullptr, std::to_string(d.passes));
    return d;
}

Decision launch(const model_description::ModelDescription* description, std::optional<Name> tier,
                std::string_view option) {
    const std::string text(option);
    const char* option_text = text.empty() ? nullptr : text.c_str();
    const char* env = envcfg::lookup_unrecorded(kEnv);
    if (!description) return resolve(core::LoopSpec{}, tier.value_or(Name::standard), option_text, env);
    const Name resolved = tier ? *tier : model_default_tier(*description);
    std::string_view cell;
    if (const auto* value = description->find("presets.quality.loop"))
        if (const auto* word = std::get_if<std::string>(&value->data)) cell = *word;
    return resolve(*description, resolved, option_text, env, cell);
}

void admit(const Decision& decision) {
    if (!decision.changes_schedule()) return;
    throw std::invalid_argument(std::string(kOption) + " " + decision.value.word + " selects " +
                                std::to_string(decision.passes) + " passes (native " + std::to_string(decision.native) +
                                "): no engine executes a run-time loop depth in this build");
}

}  // namespace strix::profile::loop

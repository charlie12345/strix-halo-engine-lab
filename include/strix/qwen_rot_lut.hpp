#pragma once
// Qwen family adapter of the rot-lut pack binding (strix/rot_lut_manifest_plan.hpp): the tensors of a Qwen GGUF whose
// decode sites dispatch through a bound pack. Names only; the plan, the residency and every launch are shared.
//   head            output.weight                                   vocabulary head (one row, windows, cohort pieces)
//   routed banks    blk.N.ffn_{gate,up,down}_exps.weight            one group per block, bound together
//   shared expert   blk.N.ffn_{gate,up,down}_shexp.weight  (Q8_0)   q8_rows sites
//   dense           blk.N.ssm_out.weight                   (Q8_0)   q8_rows sites
// The dense groups are the ones whose q8_rows sites already read registered decode copies on every decode form (the
// plain step and its windows); GDN input, QSA and the hyper-connections keep their stored weights.
#include "strix/onfly_i4.hpp"
#include "strix/rot_lut_manifest_plan.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace strix {

[[nodiscard]] inline std::optional<rot_lut_manifest::SiteOf> qwen_rot_lut_site(const ManifestTensor& t) {
    using weight::rot_lut::Site;
    constexpr std::uint32_t q8_0 = 8U;
    const std::string_view name = t.name;
    if (name == "output.weight") return rot_lut_manifest::SiteOf{Site::head, {}};
    if (!name.starts_with("blk.")) return std::nullopt;
    const auto block_end = name.find('.', 4U);
    if (block_end == std::string_view::npos) return std::nullopt;
    const auto leaf = name.substr(block_end + 1U);
    const std::string group(name.substr(0U, block_end));
    if (leaf == "ffn_gate_exps.weight") return rot_lut_manifest::SiteOf{Site::routed_gate, group};
    if (leaf == "ffn_up_exps.weight") return rot_lut_manifest::SiteOf{Site::routed_up, group};
    if (leaf == "ffn_down_exps.weight") return rot_lut_manifest::SiteOf{Site::routed_down, group};
    if (t.ggml_type != q8_0) return std::nullopt;
    switch (onfly_i4::classify(name)) {
    case onfly_i4::shared_expert: return rot_lut_manifest::SiteOf{Site::shared_expert, {}};
    case onfly_i4::gdn_out: return rot_lut_manifest::SiteOf{Site::dense, {}};
    default: return std::nullopt;
    }
}

}  // namespace strix

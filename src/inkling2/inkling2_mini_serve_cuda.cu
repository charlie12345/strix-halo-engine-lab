#include "inkling2_mini_serve_device.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/device/cuda_enumerator.hpp"

namespace strix::inkling2 {

MiniServeCohort make_mini_cuda_cohort(const MiniServeOptions& opt) {
    // The device binding lives for the process. A reference declaration here triggers
    // GCC -Wdangling-reference because bind_cuda takes a temporary request.
    const auto* bound = serve::measure_startup("cuda_device_gate", [&] {
        return &device::bind_cuda(mini_serve_device_request(opt), opt.devices_path);
    });
    const int requested = strix::envcfg::integer("STRIX_INKLING_COLD_LAYERS", 0);
    const auto cold_layers = !bound->visible.integrated && requested > 0 ? static_cast<unsigned>(requested) : 0U;
    if (cold_layers) std::cerr << "Inkling cold expert layers " << cold_layers << '\n';
    const auto& arch = bound->visible.arch;
    const auto device = arch == "sm_120" || arch == "sm_121" ? lowprec::Device::sm_120 : lowprec::Device::unknown;
    opt.decode_step.require_native(device == lowprec::Device::sm_120);
    const auto grouped = lowprec::grouped_decode_capability(lowprec::capabilities(device), opt.cuda_fixed_grouped_moe);
    // Binding: the FAST profile default is HIP-only (shared resolver); an explicit setting keeps its CUDA route.
    bool wide = opt.wide_grouped_moe;
    // The resident step plan requests one fixed grouped image through the resolver, not through the raw setting.
    if (wide && !opt.cuda_fixed_grouped_moe && envcfg::text("STRIX_INK_WIDE_GROUPED_MOE") == nullptr) {
        const auto decision = serve::resolve_hip_grouped_moe({.profile_default = true, .backend = "cuda"});
        serve::report_hip_moe_default(decision, serve::kHipWideGroupedSwitch, "fast-default",
                                      profile::DeclineOrigin::backend, std::cerr);
        wide = decision.grouped;
    }
    if (wide && grouped.min_rows == 0U)
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires a CUDA SM120 device");
    return make_mini_device_cohort(opt, *bound, "CUDA", cold_layers,
                                  wide ? grouped : lowprec::GroupedDecodeCapability{});
}

} // namespace strix::inkling2

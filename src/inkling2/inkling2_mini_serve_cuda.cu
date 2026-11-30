#include "inkling2_mini_serve_device.hpp"
#include "strix/device/cuda_enumerator.hpp"

namespace strix::inkling2 {

MiniServeCohort make_mini_cuda_cohort(const MiniServeOptions& opt) {
    // Copy the budget out: binding a reference to a call that takes a temporary request trips
    // GCC -Wdangling-reference, although bind_cuda returns process-lifetime state.
    const auto& bound = device::bind_cuda(mini_serve_device_request(opt), opt.devices_path);
    const auto budget = bound.budget;
    const int requested = strix::envcfg::integer("STRIX_INKLING_COLD_LAYERS", 0);
    const auto cold_layers = !bound.visible.integrated && requested > 0 ? static_cast<unsigned>(requested) : 0U;
    if (cold_layers) std::cerr << "Inkling cold expert layers " << cold_layers << '\n';
    // Stay within one shared dense decode window for the entire cohort.
    return make_mini_device_cohort(opt, budget, "CUDA", cuda_core::kMaxRows, cold_layers);
}

} // namespace strix::inkling2

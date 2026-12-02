#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2_mini_serve_device.hpp"
#include "strix/device/hip_gate.hpp"

namespace strix::inkling2 {

MiniServeCohort make_mini_hip_cohort(const MiniServeOptions& opt) {
    const auto& bound = serve::measure_startup("hip_device_gate", [&]() -> const device::Bound& {
        return device::bind_hip(mini_serve_device_request(opt), opt.devices_path);
    });
    const auto grouped = lowprec::grouped_decode_capability(
        lowprec::capabilities(lowprec::device_for_gfx(bound.visible.arch)));
    if (opt.wide_grouped_moe && grouped.min_rows == 0U)
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires an RDNA3 or RDNA3.5 HIP device");
    if (opt.wide_grouped_moe && !mini_served_packed_decode(true, opt.served_cli_route,
                                                         opt.packed_decode_flag, opt.grouped_decode_flag))
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires packed HIP decode");
    return make_mini_device_cohort(opt, bound.budget, "HIP", 0U,
                                  opt.wide_grouped_moe ? grouped : lowprec::GroupedDecodeCapability{});
}

} // namespace strix::inkling2

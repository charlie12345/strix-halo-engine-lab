#pragma once
// Bound rot-lut pack matrices for the q8_rows sites (strix/hip_rot_lut_binding.hpp): a launch whose EVERY segment has a
// registered rot-lut matrix of its exact shape runs the pack's integer evaluation instead of the site's Q8_0 kernels;
// any other launch is untouched. Three launches on the caller's stream:
//   rot_lut_stage_kernel<Site>   the A8 input stage (pack_a8) reading row_input(site, r) in place;
//   hip_rot_lut::integer_rows    per segment: rows_valu for 1 .. 4 rows, tile_iu8 above (one identity);
//   rot_lut_store_kernel<Site>   Site::store(out, row, value) for every element: the site's own epilogue.
// Not taken by head-input and paired-store sites (their store reads more than one projection result), by sites wider
// than kMaxBoundRows (64) rows (wider prompt rows and unions keep the stored weights), or while a graph emitter names its
// kernels through the INT4 launch observer. Such a launch of a bound matrix is one strix-decline/v1 row per site form.
// Compiled only into translation units that define STRIX_Q8_ROWS_ROT_LUT (the engine launchers that link the
// binding); every other includer of hip_q8_rows_gemv.hpp is unchanged.
// Included from hip_q8_rows_gemv.hpp (namespace strix::q8_rows).
static_assert(kMaxSegments <= hip_rot_lut::kMaxBoundSegments,
    "graph workspace preparation must cover every combined dense segment");

template <class Site>
__global__ __launch_bounds__(32) void rot_lut_stage_kernel(Site site, core::iu4r_a8::ActivationWords* codes, float* scales) {
    const unsigned r = blockIdx.y, width = site.width;
    const auto* x = row_input(site, r);
    core::iu4r::stage_row_block(
        [x](unsigned k) {
            if constexpr (sizeof(typename Site::Input) == 2U) return __uint_as_float(static_cast<std::uint32_t>(x[k]) << 16U);
            else return x[k];
        },
        // The lane as the family's INT4 kernel names it (tid & 31): with the unmasked id the shared rotation's lane
        // tests compile differently in that kernel too (same values, other instructions).
        threadIdx.x & 31U, blockIdx.x, codes + static_cast<std::size_t>(r) * (width / 8U),
        scales + static_cast<std::size_t>(r) * (width / 256U));
}

// values: segment m at values + Site::rows * first[m], row-major [row][output of the segment].
template <class Site>
__global__ __launch_bounds__(256) void rot_lut_store_kernel(Site site, const float* values) {
    const std::uint32_t out = blockIdx.x * 256U + threadIdx.x;
    if (out >= site.outputs) return;
    unsigned m = 0;
#pragma unroll
    for (unsigned s = 1; s < kMaxSegments; ++s)
        if (s < site.segments.count && out >= site.segments.first[s]) m = s;
    const std::uint32_t first = site.segments.first[m], n = site.segments.first[m + 1U] - first;
    const float* v = values + static_cast<std::size_t>(Site::rows) * first + (out - first);
    // Up to 8 rows are straight-line stores. A wider site (64 rows) keeps the loop: unrolled, its per-row store
    // operands exceed the scalar registers and spill.
    if constexpr (Site::rows <= 8U) {
#pragma unroll
        for (unsigned r = 0; r < Site::rows; ++r) site.store(out, r, v[static_cast<std::size_t>(r) * n]);
    } else {
#pragma unroll 1
        for (unsigned r = 0; r < Site::rows; ++r) site.store(out, r, v[static_cast<std::size_t>(r) * n]);
    }
}

// A site form the pack evaluation does not serve keeps its incumbent launch; when one of its segments is a bound
// matrix that is recorded (once per form and reason in the process).
template <class Site> void rot_lut_rows_declined(const Site& site, std::atomic<bool>& noted, const char* why) {
    if (noted.load(std::memory_order_relaxed)) return;
    const unsigned count = site.segments.count < kMaxSegments ? site.segments.count : kMaxSegments;
    for (unsigned m = 0; m < count; ++m)
        if (hip_rot_lut::registered(site.segments.weights[m])) {
            if (!noted.exchange(true)) hip_rot_lut::record_site_decline("dense_rows", why);
            return;
        }
}

// True when the pack evaluation launched.
template <class Site> bool launch_rot_lut_rows(const Site& site, hipStream_t stream) {
    if (hip_rot_lut::bound_count() == 0U) return false;
    if constexpr (Site::rows > hip_rot_lut::kMaxBoundRows || head_input_of<Site>() || paired_store_of<Site>()) {
        static std::atomic<bool> noted{false};
        rot_lut_rows_declined(site, noted, Site::rows > hip_rot_lut::kMaxBoundRows
            ? "more rows than one pack launch takes (prompt rows or a wide union run the stored weights)"
            : head_input_of<Site>() ? "head-input rows read several inputs per launch"
                                    : "paired-store rows fold two projections in one store");
        return false;
    } else {
        if (iu4_launch_observer() != nullptr) {
            static std::atomic<bool> noted{false};
            rot_lut_rows_declined(site, noted, "a graph emitter names its kernels (the pack evaluation is eager only)");
            return false;
        }
        const unsigned width = site.width, count = site.segments.count;
        if (count == 0U || count > kMaxSegments || width == 0U || width % 256U != 0U ||
            site.segments.first[0] != 0U || site.segments.first[count] != site.outputs)
            return false;
        std::shared_ptr<const hip_rot_lut::BoundMatrix> bound[kMaxSegments];
        for (unsigned m = 0; m < count; ++m) {
            bound[m] = hip_rot_lut::find_bound(site.segments.weights[m], site.segments.first[m + 1U] - site.segments.first[m], width);
            if (!bound[m]) return false;
        }
        const auto ws = hip_rot_lut::workspace(stream, hip_rot_lut::a8_code_words(Site::rows, width),
            hip_rot_lut::a8_scales(Site::rows, width), std::size_t{Site::rows} * site.outputs);
        STRIX_HIP_LAUNCH_GGL(Wave32, rot_lut_stage_kernel<Site>, dim3(width / 256U, Site::rows), dim3(32U), 0U, stream, site,
            reinterpret_cast<core::iu4r_a8::ActivationWords*>(ws.codes), ws.scales);
        auto status = hipGetLastError();
        for (unsigned m = 0; m < count && status == hipSuccess; ++m)
            status = hip_rot_lut::integer_rows(bound[m]->view, ws.codes, ws.scales, Site::rows,
                ws.out + std::size_t{Site::rows} * site.segments.first[m], stream);
        if (status == hipSuccess) {
            STRIX_HIP_LAUNCH_GGL(Wave32, rot_lut_store_kernel<Site>, dim3((site.outputs + 255U) / 256U), dim3(256U), 0U, stream, site,
                static_cast<const float*>(ws.out));
            status = hipGetLastError();
        }
        if (status != hipSuccess)
            throw std::runtime_error(std::string("q8_rows: rot-lut pack launch: ") + hipGetErrorString(status));
        hip_rot_lut::rows_launches.fetch_add(1U, std::memory_order_relaxed);
        return true;
    }
}

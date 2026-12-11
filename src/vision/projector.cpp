// Shared projector ops of the vision runtime (host side): the FP64 activation and the host graph of
// DenseOps::merge_project. Built without contraction into FMA (non-MSVC), as the family projectors were: the rows
// are cache content, and the device kernel evaluates the same formula in the same order.
#include "strix/vision/encoder.hpp"

#include "encoder_layout.hpp"
#include "strix/env_flags.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::vision {

bool Encoder::project_device() {
    static const bool on = envcfg::flag("STRIX_VISION_PROJECT_DEVICE", true);
    return on;
}

// The packed projector is a form of the device projector: with STRIX_VISION_PROJECT_DEVICE=0 it is off whatever
// STRIX_VISION_PROJECT_PACKED says, so no adapter reports resident hidden rows to the host projector.
bool Encoder::project_packed_device() { return project_device() && EncoderForms::from_env().packed_project; }

const char* Encoder::effective_arithmetic(const EncoderOptions& o) {
    // One interned string per option set (32 of them), built once: the pointers stay valid for the process.
    static const std::array<std::string, 32> names = [] {
        std::array<std::string, 32> table;
        for (unsigned i = 0; i < table.size(); ++i) {
            std::string& s = table[i];
            s = (i & 1U) ? kArithmeticAttn2 : kArithmetic;
            if (i & 2U) s += "-split-v1";
            if (i & 4U) s += "-keys-v1";
            if (i & 8U) s += "-project-device-f64-v1";
            if (i & 16U) s += "-packed-v1";
        }
        return table;
    }();
    // The projector suffix states the device chain (FP64 activation kernel). A packed-cell projector runs that chain
    // only with forms.packed_project; without it merge_project() is the host graph, the rows are those of
    // STRIX_VISION_PROJECT_DEVICE=0 and the string says so. A family whose projector never calls merge_project()
    // (EncoderOptions::host_projector) runs no device chain under any switch.
    const bool device = project_device() && !o.host_projector;
    const bool chain = device && (!o.packed_cell_projector || o.forms.packed_project);
    const unsigned index = (o.attention_terms == 2U ? 1U : 0U) | (o.split_activations ? 2U : 0U) | (o.forms.key_range ? 4U : 0U) |
                           (chain ? 8U : 0U) | (device && o.forms.packed_project ? 16U : 0U);
    return names[index].c_str();
}

const char* Encoder::effective_arithmetic(unsigned attention_terms) {
    EncoderOptions o;
    o.attention_terms = attention_terms;
    return effective_arithmetic(o);
}

layout::ProjectorGeometry layout::merge_geometry(unsigned grid_h, unsigned grid_w, unsigned ratio) {
    constexpr auto limit = std::numeric_limits<unsigned>::max();
    const std::uint64_t h = grid_h, w = grid_w, r = ratio;
    if (!h || !w || !r || h * w > limit || r * r > limit)
        throw std::invalid_argument("vision encoder: merge projector grid");
    const auto mh = (h + r - 1U) / r, mw = (w + r - 1U) / r;
    // The unchanged unshuffle kernel uses unsigned coordinates, including zero-filled edge cells.
    if (mh * mw > limit || mh * r > limit || mw * r > limit)
        throw std::invalid_argument("vision encoder: merge projector grid range");
    return {static_cast<unsigned>(h * w), static_cast<unsigned>(mh), static_cast<unsigned>(mw),
            static_cast<unsigned>(mh * mw), 0};
}

layout::ProjectorGeometry layout::projector_geometry(const EncoderOutput& hidden, unsigned grid_h, unsigned grid_w,
                                                     const MergeProjector& m, const float* rows, bool resident) {
    auto g = merge_geometry(grid_h, grid_w, m.ratio);
    const std::uint64_t in = std::uint64_t{hidden.width} * m.ratio * m.ratio;
    // Leave room for GEMM panel padding in unsigned dimensions on both backends.
    constexpr auto limit = std::numeric_limits<unsigned>::max() - 127U;
    if (!hidden.width || !rows || !m.w1 || !m.w2 || hidden.rows != std::uint64_t{g.rows} + m.row_offset ||
        (m.layout == MergeProjector::Layout::packed_cells && (grid_h % m.ratio || grid_w % m.ratio)) ||
        in > limit || m.w1.cols != in ||
        m.w1.rows > limit || m.w2.rows > limit || m.w2.cols != m.w1.rows)
        throw std::invalid_argument("vision encoder: merge projector operands");
    const auto elements = [](std::size_t n, std::size_t width) {
        if (!width || n > std::numeric_limits<std::size_t>::max() / sizeof(float) / width)
            throw std::invalid_argument("vision encoder: merge projector storage range");
        return n * width;
    };
    const auto hidden_size = elements(hidden.rows, hidden.width);
    if (!resident && hidden.hidden.size() != hidden_size)
        throw std::invalid_argument("vision encoder: merge projector hidden rows");
    g.in = static_cast<unsigned>(in);
    (void)elements(g.tokens, round_up(g.in, kGemmIn));
    (void)elements(g.tokens, round_up(static_cast<unsigned>(m.w1.rows), kGemmIn));
    (void)elements(g.tokens, round_up(static_cast<unsigned>(m.w2.rows), kGemmOut));
    return g;
}

float activate(Activation a, float v) {
    const double x = static_cast<double>(v);
    switch (a) {
        case Activation::gelu: return static_cast<float>(0.5 * x * (1.0 + std::erf(x * 0.70710678118654752440)));
        case Activation::gelu_tanh: return static_cast<float>(0.5 * x * (1.0 + std::tanh(0.79788456080286535588 * (x + 0.044715 * x * x * x))));
        case Activation::silu: return static_cast<float>(x / (1.0 + std::exp(-x)));
    }
    return v;
}

unsigned MergeProjector::tokens(unsigned grid_h, unsigned grid_w) const {
    return layout::merge_geometry(grid_h, grid_w, ratio).tokens;
}

void DenseOps::merge_project(const EncoderOutput& hidden, unsigned grid_h, unsigned grid_w, const MergeProjector& m, float* rows) {
    const unsigned R = m.ratio, W = hidden.width;
    const auto g = layout::projector_geometry(hidden, grid_h, grid_w, m, rows);
    const unsigned mh = g.mh, mw = g.mw, tokens = g.tokens;
    const std::size_t in = g.in, P = m.w1.rows;
    const float* input = hidden.hidden.data() + std::size_t{m.row_offset} * W;
    std::vector<float> merged;
    if (m.layout == MergeProjector::Layout::raster) {
        // Unshuffle; the vector starts as zeros, so cells past the grid edge stay zero.
        merged.resize(std::size_t{tokens} * in);
        for (unsigned my = 0; my < mh; ++my)
            for (unsigned mx = 0; mx < mw; ++mx) {
                float* dst = &merged[(std::size_t{my} * mw + mx) * in];
                for (unsigned dy = 0; dy < R; ++dy)
                    for (unsigned dx = 0; dx < R; ++dx) {
                        if (my * R + dy >= grid_h || mx * R + dx >= grid_w) continue;
                        const float* src = input + (std::size_t{my * R + dy} * grid_w + mx * R + dx) * W;
                        const unsigned slot = m.row_major ? dy * R + dx : dx * R + dy;
                        for (unsigned c = 0; c < W; ++c) dst[std::size_t{c} * R * R + slot] = src[c];
                    }
            }
        input = merged.data();
    }
    std::vector<float> mid(std::size_t{tokens} * P);
    linear(m.w1, m.b1, input, tokens, mid.data());
    merged = {};
    layout::parallel_ranges(mid.size(), 16U, [&](std::size_t i0, std::size_t i1) {  // elementwise: the split cannot change a value
        for (std::size_t i = i0; i < i1; ++i) mid[i] = activate(m.act, mid[i]);
    });
    linear(m.w2, m.b2, mid.data(), tokens, rows);
}

}  // namespace strix::vision

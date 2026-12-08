// Shared HC: DeclaredArithmetic equals, bit for bit, the two model-named arithmetic structs it replaces (the DSpark
// raw-with-squares form and the GLM projected form); WideGeometry derives the wide-projection constants from the
// model description.

#include "core/hc_core.hpp"
#include "core/hc_geometry.hpp"
#include "core/hc_recompute.hpp"
#include "glm/common/glm_math.hpp"
#include "hip_hc_geometries.hpp"
#include "strix/deepseek41/dspark/ds41_dspark.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>

namespace {
namespace hc = strix::core::hc;
namespace ds = strix::ds41::dspark;
namespace glm = strix::glm;
namespace data = strix::model_data::qwen3_8_flash_next;

int failures = 0;
void same(float actual, float expected, const char* what, unsigned index) {
    if (std::bit_cast<std::uint32_t>(actual) != std::bit_cast<std::uint32_t>(expected)) {
        ++failures;
        std::fprintf(stderr, "%s[%u]: %a != %a\n", what, index, static_cast<double>(actual), static_cast<double>(expected));
    }
}

using Geometry = hc::WideGeometry<strix::model::narrow<unsigned>(data::dims::hidden), strix::model::narrow<unsigned>(data::hc::count),
                                  strix::model::narrow<unsigned>(data::hc::lowrank)>;
static_assert(Geometry::width == 10240U && Geometry::stages == 320U && Geometry::stage_pitch == 40U);
static_assert(Geometry::rank_blocks == 10U && Geometry::down_pack_halves == 320U * 10240U);
static_assert(Geometry::up_pack_halves == 4U * 2560U * 320U);
static_assert(Geometry::width_blocks == 320U && Geometry::stream_stages == 80U);
// The split-K tile policy the hyper-mix bodies were written for (16 waves x 32 lanes x float4).
using Split = hc::SplitTiles<Geometry>;
static_assert(Split::tile == 640U && Split::parts == 5U && Split::part == 128U && Split::tile_blocks == 20U &&
              Split::part_blocks == 4U && Split::tiles_per_stream == 4U);
using Fast = hc::GeometryList<Geometry>;
static_assert(hc::find_geometry(Fast{}, 2560U, 4U, 320U) == 0U && hc::find_geometry(Fast{}, 2048U, 4U, 256U) == Fast::size);
static_assert(hc::has_width(Fast{}, 10240U) && !hc::has_width(Fast{}, 8192U));

// Verify that the full-width CTA addresses every uint4 in the incumbent 64-column
// pack for each row-tile geometry, including the last output and K32 block.
template <class G, unsigned RT>
constexpr bool recompute_pack_matches() {
    using Tile = hc::RecomputeProjectionTile<G, RT>;
    if (Tile::rows != 16U * RT || Tile::threads != (RT == 1U ? 128U : 256U)) return false;
    for (unsigned column = 0; column < G::rank; ++column)
        for (unsigned word = 0; word < 4U; ++word)
            for (unsigned stage = 0; stage < G::stages; ++stage) {
                const auto packed_half =
                    ((std::uint64_t{column / 64U} * G::stages + stage) * 64U + column % 64U) * 32U;
                if (Tile::weight_vector(column * 4U + word, stage) * 8U != packed_half + word * 8U)
                    return false;
            }
    return true;
}

using Prompt = strix::hc_geometries::Qwen4;
static_assert(hc::recompute_page_pitch(Prompt::width * 2U));
static_assert(hc::recompute_mirror_pitch((Prompt::width + Prompt::rank) * 4U, Prompt::width * 2U));
static_assert(!hc::recompute_mirror_pitch(32768U, Prompt::width * 2U) &&
              !hc::recompute_mirror_pitch(16392U, Prompt::width * 2U) &&
              !hc::recompute_mirror_pitch(16368U, Prompt::width * 2U));
static_assert(hc::prompt_recompute_enabled(1U, true, true, false) &&
              hc::prompt_recompute_enabled(2U, true, true, true) &&
              !hc::prompt_recompute_enabled(0U, true, true, true) &&
              !hc::prompt_recompute_enabled(2U, true, true, false) &&
              !hc::prompt_recompute_enabled(1U, false, true, true) &&
              !hc::prompt_recompute_enabled(1U, true, false, true));

// One-row lane-chain HC output CTA (LaneChainOutputCta): every (stream, feature) output of a CTA has exactly one
// (wave, lane), lane L reads row L of its wave's tile (the streams' slices back to back), Features 32 is the incumbent
// sizing, and the Qwen4 rank-256 4-stream CTA of Features 16 fits seven per 128 KiB WGP (140 >= 128 CTAs of a row
// resident in one round; the 32-feature CTA fits three, 60 of 64).
template <std::uint32_t Features>
bool output_cta_maps(std::uint32_t streams, std::uint32_t rank) {
    using Cta = hc::LaneChainOutputCta<Features>;
    if (!Cta::admits(2048U, streams)) return false;
    unsigned seen[8][32] = {};
    for (std::uint32_t wave = 0; wave < Cta::waves(streams); ++wave)
        for (std::uint32_t lane = 0; lane < 32U; ++lane) {
            const auto stream = Cta::stream(wave, lane), feature = Cta::feature(lane);
            if (stream >= streams || feature >= Features) return false;
            ++seen[stream][feature];
            // Row offset of the lane's weights inside the wave tile: slice j = lane / Features, row feature.
            const auto slice = static_cast<std::uint64_t>(stream - wave * Cta::streams_per_wave);
            if (slice * Cta::template stream_bytes<false>(rank) + feature * hc::LaneChainTile<false>::row_bytes(rank) !=
                static_cast<std::uint64_t>(lane) * hc::LaneChainTile<false>::row_bytes(rank)) return false;
        }
    for (std::uint32_t stream = 0; stream < streams; ++stream)
        for (std::uint32_t feature = 0; feature < Features; ++feature)
            if (seen[stream][feature] != 1U) return false;
    return Cta::template stream_bytes<false>(rank) % 16U == 0U && Cta::template stream_bytes<true>(rank) % 16U == 0U &&
        Cta::waves(streams) * 32U == streams * Features;
}

}  // namespace

int main() {
    unsigned state = 12345U;
    for (unsigned i = 0; i < 20000U; ++i) {
        state = state * 1664525U + 1013904223U;
        const float x = (static_cast<float>(state >> 8U) / 8388608.0F - 1.0F) * (i % 7U == 0U ? 120.0F : 12.0F);
        same(hc::DeclaredArithmetic::sigmoid(x), ds::sigmoid(x), "sigmoid/dspark", i);
        same(hc::DeclaredArithmetic::sigmoid(x), glm::sigmoid(x), "sigmoid/glm", i);
        same(hc::DeclaredArithmetic::exp(x), glm::declared_exp(x), "exp/glm", i);
        same(hc::DeclaredArithmetic::exp(x), strix::ds41::declared_exp(x), "exp/ds41", i);
        const float ss = (x < 0.0F ? -x : x) * 977.0F;
        same(hc::DeclaredArithmetic::rstd(ss, 5120U, 1.0e-6F), ds::rstd_of(ss, 5120U, 1.0e-6F), "rstd/dspark", i);
        same(hc::DeclaredArithmetic::rstd(ss, 4096U, 1.0e-6F), glm::inv_sqrt(ss / static_cast<float>(4096U) + 1.0e-6F), "rstd/glm", i);
    }
    // Wide HC injection admission over the described geometries: the Qwen4 geometry is prompt-only WMMA (never Fast),
    // so its default Q8_0 injection keeps the prompt WMMA forms; the Flash Next geometry is Fast and keeps FP32 only.
    namespace geo = strix::hc_geometries;
    using Q4 = geo::Qwen4;
    using FN = geo::FlashNext;
    // The wide rows launcher keys its Fast (fixed-layout) forms on the FixedLayout list (hc_pinned_geometry); Qwen4
    // also instantiates the trait-based Fast forms (geo::fast) but its wide prompt rows take the WMMA forms.
    const auto fixed = [](std::uint64_t h, std::uint64_t s, std::uint64_t r) {
        return strix::core::hc::find_geometry(geo::FixedLayout{}, h, s, r) != geo::FixedLayout::size;
    };
    const bool q4_fast = fixed(Q4::hidden, Q4::streams, Q4::rank);
    const bool fn_fast = fixed(FN::hidden, FN::streams, FN::rank);
    const auto expect = [](bool ok, const char* what) {
        if (!ok) { ++failures; std::fprintf(stderr, "wide injection: %s\n", what); }
    };
    expect(!q4_fast && geo::prompt_wmma(Q4::hidden, Q4::streams, Q4::rank), "Qwen4 is a prompt-only WMMA geometry");
    expect(fn_fast, "Flash Next is a Fast geometry");
    for (std::uint32_t type = 0; type < 16U; ++type) {
        expect(geo::wide_injection(q4_fast, false, type) && geo::wide_injection(fn_fast, false, type), "no injection admits");
        expect(geo::wide_injection(q4_fast, true, type) == (type == 0U || type == 8U), "Qwen4 prompt WMMA: FP32 or Q8_0");
        expect(geo::wide_injection(fn_fast, true, type) == (type == 0U), "Fast forms: FP32 only");
    }
    expect(recompute_pack_matches<Geometry, 1U>() && recompute_pack_matches<Geometry, 2U>() &&
           recompute_pack_matches<Geometry, 4U>(), "FlashNext recompute weight pack");
    expect(recompute_pack_matches<Prompt, 1U>() && recompute_pack_matches<Prompt, 2U>() &&
           recompute_pack_matches<Prompt, 4U>(), "Qwen4 recompute weight pack");
    for (const std::uint32_t rank : {32U, 64U, 256U, 320U, 512U})
        for (const std::uint32_t streams : {2U, 4U, 8U}) {
            expect(output_cta_maps<32U>(streams, rank) && output_cta_maps<16U>(streams, rank), "output CTA map 32/16");
            if (streams % 4U == 0U) expect(output_cta_maps<8U>(streams, rank), "output CTA map 8");
            expect(hc::LaneChainOutputCta<32U>::lds_bytes(streams, rank) == streams * (34ULL * rank + 128ULL),
                   "output CTA 32 keeps the incumbent LDS size");
            expect(2U * hc::LaneChainOutputCta<16U>::lds_bytes(streams, rank) == hc::LaneChainOutputCta<32U>::lds_bytes(streams, rank),
                   "output CTA 16 halves the LDS");
        }
    expect(!hc::LaneChainOutputCta<16U>::admits(2048U, 3U) && !hc::LaneChainOutputCta<16U>::admits(2056U, 4U),
           "output CTA 16 declines odd streams and hidden % 16");
    expect(hc::LaneChainOutputCta<16U>::lds_bytes(4U, 256U) == 17664U && 7U * 17664U <= 131072U && 3U * 35328U <= 131072U &&
           4U * 35328U > 131072U &&
           hc::LaneChainOutputCta<32U>::lds_bytes(4U, 256U) == 35328U, "Qwen4 output CTA LDS 35,328 -> 17,664 bytes");
    if (failures != 0) return 1;
    std::puts("hc geometry tests PASS");
    return 0;
}

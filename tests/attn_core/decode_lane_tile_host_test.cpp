#include "attn_core/decode_lane_tile.hpp"
#include "serve/resident_attention_layout.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <string_view>

namespace {

using strix::attn_core::DecodeLaneTile;
using Panel = strix::attn_core::DecodeQueryPanel<3U, 16U>;

void query_panels() {
    static_assert(Panel::positions == 5U);
    for (unsigned rows = 1U; rows <= DecodeLaneTile::rows; ++rows) {
        std::array<unsigned, DecodeLaneTile::rows * 3U> owners{};
        unsigned panels = 0U;
        for (unsigned panel = 0U; Panel::row(panel, 0U) < rows; ++panel) {
            ++panels;
            for (unsigned query = 0U; query < 16U; ++query) {
                const auto row = Panel::row(panel, query);
                if (Panel::valid(query) && row < rows) ++owners[row * 3U + Panel::head(query)];
            }
        }
        assert(panels == (rows <= 5U ? 1U : 2U));
        for (unsigned i = 0U; i < owners.size(); ++i) assert(owners[i] == (i < rows * 3U ? 1U : 0U));
    }
}

void windows() {
    // All partitions of 12 packed rows, including a full verify window
    // starting behind a singleton and runs longer than a query tile.
    constexpr unsigned width = 12U;
    for (unsigned boundaries = 0U; boundaries < 1U << (width - 1U); ++boundaries) {
        const auto continues = [&](unsigned i) { return (boundaries & (1U << (i - 1U))) == 0U; };
        unsigned cursor = 0U;
        for (unsigned first = 0U; first < width; ++first) {
            const auto count = DecodeLaneTile::count(first, width, continues);
            if (first < cursor) {
                assert(count == 0U);
                continue;
            }
            assert(first == cursor);
            assert(count != 0U && count <= DecodeLaneTile::rows);
            for (unsigned offset = 1U; offset < count; ++offset) assert(continues(first + offset));
            cursor += count;
            assert(count == DecodeLaneTile::rows || cursor == width || !continues(cursor));
        }
        assert(cursor == width);
    }
}

void resolver() {
    using strix::cuda_core::PreparedDecodeLanes;
    using strix::profile::Name;
    using strix::serve::cuda_decode_lane_layout;
    for (const char* value : std::array<const char*, 4>{nullptr, "0", "1", "invalid"}) {
        const auto env = [value](const char* key) -> const char* {
            return std::string_view(key) == strix::attn_core::kDecodeLaneRows8Env ? value : nullptr;
        };
        assert(cuda_decode_lane_layout(Name::standard, env) == PreparedDecodeLanes::legacy);
        assert(cuda_decode_lane_layout(Name::quality, env) == PreparedDecodeLanes::legacy);
        const auto candidate = value && std::string_view(value) == "1"
            ? PreparedDecodeLanes::packed_queries : PreparedDecodeLanes::four_rows;
        assert(cuda_decode_lane_layout(Name::fast, env) == candidate);
        assert(cuda_decode_lane_layout(Name::turbo, env) == candidate);
    }
}

}  // namespace

int main() {
    query_panels();
    windows();
    resolver();
    std::puts("decode lane query panels, 2048 window partitions and profile policy PASS");
}

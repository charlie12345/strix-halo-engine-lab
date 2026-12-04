// expert_tile_plan::build_host vs a brute-force reference.
// Docs: wave4/merge/moeport-SPEC.md

#include "moe_core/expert_tile_plan.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace etp = strix::moe_core::expert_tile_plan;

namespace {

// Brute force: stable sort assignments by expert, pad each expert to the tile.
void reference(const std::vector<int>& ids, unsigned experts, etp::Plan p, std::vector<unsigned>& tiles,
               std::vector<unsigned>& sorted) {
    tiles.assign(etp::tiles_len(p), 0u);
    for (unsigned t = 0; t < p.max_ctas; ++t) tiles[t] = etp::kEmpty;
    sorted.assign(p.rows, etp::kEmpty);
    unsigned row = 0u;
    unsigned live = 0u;
    for (unsigned e = 0; e < experts; ++e) {
        std::vector<unsigned> mine;
        for (size_t a = 0; a < ids.size(); ++a)
            if (ids[a] == static_cast<int>(e)) mine.push_back(static_cast<unsigned>(a));
        for (size_t i = 0; i < mine.size(); ++i) {
            if (i % p.tile == 0u) {
                tiles[live] = e;
                ++live;
            }
            sorted[row + i] = mine[i];
            tiles[p.max_ctas + live - 1u] = row + static_cast<unsigned>(i) + 1u;
        }
        row += static_cast<unsigned>((mine.size() + p.tile - 1u) / p.tile) * p.tile;
    }
    tiles[2u * p.max_ctas] = live;
}

}  // namespace

int main() {
    std::mt19937 rng(1203u);
    const unsigned top_k = 8u;
    int failures = 0;
    int cases = 0;
    for (unsigned experts : {128u, 256u}) {
        for (unsigned rows : {1u, 2u, 4u, 8u, 16u, 64u, 512u}) {
            for (int variant = 0; variant < 3; ++variant) {
                // variant 0: uniform; 1: skewed to few experts (duplicates); 2: one expert
                std::vector<int> ids(rows * top_k);
                std::uniform_int_distribution<unsigned> any(0u, experts - 1u);
                std::uniform_int_distribution<unsigned> few(0u, 3u);
                for (auto& id : ids)
                    id = static_cast<int>(variant == 0 ? any(rng) : (variant == 1 ? few(rng) * 7u : 5u));
                unsigned max_count = 0u;
                for (unsigned e = 0; e < experts; ++e) {
                    unsigned c = 0u;
                    for (int id : ids) c += id == static_cast<int>(e) ? 1u : 0u;
                    if (c > max_count) max_count = c;
                }
                for (unsigned tile : {16u, 64u, 128u, etp::tile_rows(max_count)}) {
                    const etp::Plan p = etp::plan_for(rows, top_k, experts, tile);
                    std::vector<unsigned> tiles(etp::tiles_len(p), 0x5a5a5a5au);
                    std::vector<unsigned> sorted(p.rows, 0x5a5a5a5au);
                    etp::build_host(ids.data(), rows, top_k, experts, p, tiles.data(), sorted.data());
                    std::vector<unsigned> rt;
                    std::vector<unsigned> rs;
                    reference(ids, experts, p, rt, rs);
                    ++cases;
                    if (tiles != rt || sorted != rs || p.rows != p.max_ctas * tile) {
                        ++failures;
                        std::printf("FAIL experts=%u rows=%u variant=%d tile=%u\n", experts, rows, variant, tile);
                    }
                }
            }
        }
    }
    static_assert(etp::tile_rows(1u) == 16u && etp::tile_rows(16u) == 16u && etp::tile_rows(17u) == 64u &&
                      etp::tile_rows(64u) == 64u && etp::tile_rows(65u) == 128u,
                  "tile table");
    std::printf("expert_tile_plan: %d cases, %d failures\n", cases, failures);
    return failures == 0 ? 0 : 1;
}

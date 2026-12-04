// Host fixture of the fixed identity's attention partition (attention-partition-fixed/v1, no GPU).
//
// CPU emulation of the prepared flash schedule (src/attn_core/dense_flash_prefill.hpp flash_body + combine_body): a call
// (anchor, rows, window) is split into chunks by its plan; every chunk runs 16-key tiles in ascending order with the
// online update (alpha, per-tile ascending sum), writes a record (max, sum, PV), and the merge takes the records in
// ascending chunk order, skipping empty ones. The emulated arithmetic is FP32 in the kernel's order, so the fixture
// proves the property that matters: a row's stored bits are a function of the KEY PARTITION it is given. It checks:
//   1. fixed plan: row bits equal alone (decode lane), inside every verify block (anchor p-j, height 1..16) and in
//      every cohort of M = 1..64 lanes (grid depth = the launcher capacity), windows 0 and 1024, positions 0..4200;
//   2. negative control: the incumbent plans (block union interval, block share, cohort eager depth) break it;
//   3. plan contract: chunks are absolute multiples, cover each visible key once, splits within the workspace bound.
#include "attn_core/dense_flash_keysplit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace dense = strix::attn_core::dense;
namespace sp = strix::attn_split;
namespace mask = strix::attn_core::mask;

namespace {

int failures = 0;
void check(bool ok, const char* what, unsigned a = 0, unsigned b = 0, unsigned c = 0) {
    if (ok) return;
    if (++failures <= 12) std::printf("FAIL %s (%u, %u, %u)\n", what, a, b, c);
}

constexpr unsigned kDim = 4U;

// Row scores and values are a function of (row position, key) only: the same row in any call sees the same inputs.
float score(unsigned row, unsigned key) {
    std::uint32_t x = row * 0x9E3779B1U ^ (key + 0x7F4A7C15U) * 0x85EBCA77U;
    x ^= x >> 15; x *= 0x2C1B3C6DU; x ^= x >> 12;
    return static_cast<float>(x & 0xFFFFU) / 4096.0F - 8.0F;
}
float value(unsigned key, unsigned d) {
    std::uint32_t x = key * 0x27D4EB2DU + d * 0x165667B1U;
    x ^= x >> 13; x *= 0x5BD1E995U; x ^= x >> 15;
    return static_cast<float>(x & 0x3FFU) / 256.0F - 2.0F;
}

struct Record {
    float max = -std::numeric_limits<float>::infinity();
    float sum = 0.0F;
    float pv[kDim]{};
    bool present() const { return sum > 0.0F; }
};

// One chunk [kt_begin, kt_end) of one row (flash_body inner loop, one row of the wave).
Record run_chunk(unsigned row, unsigned window, unsigned kt_begin, unsigned kt_end) {
    Record r;
    const unsigned lo = mask::window_lo(row, window);
    for (unsigned kt = kt_begin; kt < kt_end; kt += 16U) {
        float own_scores[16];
        bool mine = false;
        float m = r.max;
        for (unsigned j = 0; j < 16U; ++j) {
            const unsigned k = kt + j;
            const bool v = k >= lo && k <= row;
            own_scores[j] = v ? score(row, k) : -std::numeric_limits<float>::infinity();
            if (v) { mine = true; m = std::max(m, own_scores[j]); }
        }
        const float alpha = mine ? std::exp2(r.max - m) : 1.0F;
        float sum = 0.0F, pv[kDim]{};
        for (unsigned j = 0; j < 16U; ++j) {
            const float p = mine ? std::exp2(own_scores[j] - m) : 0.0F;
            sum += p;
            for (unsigned d = 0; d < kDim; ++d) pv[d] += p * value(kt + j, d);
        }
        r.sum = r.sum * alpha + sum;
        for (unsigned d = 0; d < kDim; ++d) r.pv[d] = r.pv[d] * alpha + pv[d];
        if (mine) r.max = m;
    }
    return r;
}

struct Out { std::uint32_t bits[kDim]; bool operator==(const Out& o) const { return std::memcmp(bits, o.bits, sizeof bits) == 0; } };

Out finish(const float* o, float l) {
    Out out{};
    for (unsigned d = 0; d < kDim; ++d) { const float v = o[d] / l; std::memcpy(&out.bits[d], &v, 4); }
    return out;
}

// combine_body: maximum over every record, then the present ones in ascending chunk order.
Out merge(const std::vector<Record>& records) {
    float m = -std::numeric_limits<float>::infinity();
    for (const auto& r : records) m = std::max(m, r.max);
    float l = 0.0F, o[kDim]{};
    for (const auto& r : records) {
        if (!r.present()) continue;
        const float w = std::exp2(r.max - m);
        l += w * r.sum;
        for (unsigned d = 0; d < kDim; ++d) o[d] += w * r.pv[d];
    }
    return finish(o, l);
}

// Row `row` of a call over [anchor, anchor + rows) with `splits` grid chunks: the kernel's kt range per chunk.
enum class Form { fixed, block_interval, block_share };
Out row_in_call(unsigned row, unsigned anchor, unsigned rows, unsigned window, unsigned splits, unsigned chunk, Form form) {
    const unsigned last = anchor + rows - 1U;
    if (splits <= 1U) {  // direct path: one pass from the block's aligned window edge, normalised in the kernel
        const auto r = run_chunk(row, window, mask::window_lo(anchor, window) & ~15U, (last + 16U) & ~15U);
        return finish(r.pv, r.sum);
    }
    std::vector<Record> records;
    for (unsigned z = 0; z < splits; ++z) {
        unsigned kt_begin = 0, kt_end = 0;
        if (form == Form::fixed) {
            const auto plan = dense::block_key_split_plan(anchor, rows, window, false, chunk);
            kt_begin = plan.chunk_begin(z) & ~15U;
            kt_end = z < plan.splits ? (plan.chunk_end(z) + 15U) & ~15U : kt_begin;
        } else if (form == Form::block_interval) {
            const auto plan = dense::block_key_split_plan(anchor, rows, window, false);
            if (z >= plan.splits) { records.emplace_back(); continue; }
            kt_begin = plan.chunk_begin(z) & ~15U;
            kt_end = (plan.chunk_end(z) + 15U) & ~15U;
        } else {  // flash_body share form relative to the block's window edge
            const unsigned key_begin = mask::window_lo(anchor, window) & ~15U;
            const unsigned tiles = (last >> 4) - (key_begin >> 4) + 1U, share = (tiles + splits - 1U) / splits;
            kt_begin = key_begin + 16U * std::min(tiles, z * share);
            kt_end = key_begin + 16U * std::min(tiles, (z + 1U) * share);
        }
        records.push_back(run_chunk(row, window, kt_begin, std::max(kt_begin, kt_end)));
    }
    return merge(records);
}

}  // namespace

int main() {
    const unsigned context = 4096U;
    const unsigned chunk = dense::configure_fixed_identity_partition(context);
    check(chunk == 384U, "chunk of a 4096 context", chunk);
    check(dense::fixed_identity_chunk_keys() == chunk, "process setting");
    check(sp::fixed_chunk_keys(0U, 16U, 128U) == 0U && sp::fixed_chunk_keys(100U, 2U, 128U) == 0U, "degenerate chunk");

    // 3. Plan contract.
    for (unsigned window : {0U, 1024U})
        for (unsigned anchor = 0; anchor < context; anchor += 37U)
            for (unsigned rows = 1; rows <= dense::kKeySplitMaxRows; ++rows) {
                const auto plan = dense::block_key_split_plan(anchor, rows, window, false, chunk);
                const unsigned first = mask::window_lo(anchor, window), last = anchor + rows - 1U;
                check(plan.splits >= 2U && plan.splits <= dense::kKeySplitMaxChunks, "splits bound", anchor, rows, window);
                check(plan.splits <= dense::fixed_aware_capacity(window ? window + rows : last + 1U, window, chunk),
                      "capacity covers the plan", anchor, rows, window);
                unsigned covered = 0;
                for (unsigned z = 0; z < plan.splits; ++z) {
                    const unsigned b = std::max(plan.chunk_begin(z), first), e = std::min(plan.chunk_end(z), last + 1U);
                    if (z != 0U) check(plan.chunk_begin(z) % chunk == 0U, "absolute boundary", anchor, rows, z);
                    covered += e > b ? e - b : 0U;
                }
                check(covered == last - first + 1U, "every key once", anchor, rows, window);
                check(dense::small_row_key_splits(anchor, rows, window, chunk) == plan.splits, "host count = plan",
                      anchor, rows, window);
            }

    // 1 + 2. Row bits across calls.
    unsigned rows_checked = 0, incumbent_breaks = 0;
    for (unsigned window : {0U, 1024U}) {
        for (unsigned row = 0; row <= 4200U; row += (row < 300U ? 7U : 61U)) {
            const unsigned cap = dense::fixed_aware_capacity(window ? window + dense::kKeySplitMaxRows : context + 64U,
                                                             window, chunk);
            const auto alone = row_in_call(row, row, 1U, window, cap, chunk, Form::fixed);
            const auto alone_incumbent = row_in_call(row, row, 1U, window,
                dense::small_row_key_splits(row, 1U, window), 0U, Form::block_share);
            for (unsigned j = 0; j <= std::min(row, 15U); ++j)
                for (unsigned rows = j + 1U; rows <= dense::kKeySplitMaxRows; ++rows) {
                    const unsigned anchor = row - j;
                    const auto plan_splits = dense::block_key_split_plan(anchor, rows, window, false, chunk).splits;
                    // Verify block: grid depth = its plan, or the launcher capacity (z past the plan stays empty).
                    check(row_in_call(row, anchor, rows, window, plan_splits, chunk, Form::fixed) == alone,
                          "fixed: block row == alone", row, anchor, rows);
                    check(row_in_call(row, anchor, rows, window, cap, chunk, Form::fixed) == alone,
                          "fixed: capacity grid == alone", row, anchor, rows);
                    ++rows_checked;
                    const auto inc = dense::block_key_split_plan(anchor, rows, window, false);
                    const auto incumbent = window != 0U && inc.splits > 1U
                        ? row_in_call(row, anchor, rows, window, inc.splits, 0U, Form::block_interval)
                        : row_in_call(row, anchor, rows, window, dense::small_row_key_splits(anchor, rows, window), 0U,
                                      Form::block_share);
                    incumbent_breaks += incumbent == alone_incumbent ? 0U : 1U;
                }
            // Cohort of M lanes: the incumbent eager depth is the maximum over the other lanes' rules (share form).
            for (unsigned M = 1; M <= 64U; ++M) {
                const unsigned other = (row * 131U + M * 977U) % (context + 1U);
                const unsigned eager = std::max(dense::small_row_key_splits(row, 1U, window), dense::small_row_key_splits(other, 1U, window));
                const unsigned fixed_grid = dense::fixed_aware_capacity(window ? window : context, window, chunk);
                check(row_in_call(row, row, 1U, window, std::max(fixed_grid, 2U), chunk, Form::fixed) == alone,
                      "fixed: cohort lane == alone", row, M, window);
                incumbent_breaks += row_in_call(row, row, 1U, window, eager, 0U, Form::block_share) == alone_incumbent
                    ? 0U : 1U;
            }
        }
    }
    check(rows_checked > 10000U, "coverage", rows_checked);
    check(incumbent_breaks > 0U, "negative control: the incumbent partitions break a row", incumbent_breaks);
    std::printf("%s attention-partition-fixed/v1: chunk=%u, %u (row, block) pairs + cohorts M=1..64 equal to the row alone; "
                "incumbent partitions break %u of them\n", failures ? "FAIL" : "PASS", chunk, rows_checked, incumbent_breaks);
    return failures ? 1 : 0;
}

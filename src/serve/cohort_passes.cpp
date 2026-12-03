#include "strix/serve/cohort_passes.hpp"

#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"

#include <iostream>

namespace strix::serve {

bool wide_cohort_rows_enabled() {
    return envcfg::flag("STRIX_SERVE_WIDE_ROWS", true);
}

unsigned bind_wide_cohort_rows(unsigned rows, unsigned wide_rows, bool explicit_rows, const char* unavailable) {
    constexpr auto setting = "STRIX_SERVE_WIDE_ROWS";
    if (!envcfg::parse_flag(envcfg::lookup_unrecorded(setting), false) || rows == wide_rows) return rows;
    if (explicit_rows) unavailable = "explicit-packed-rows";
    if (unavailable == nullptr) return wide_rows;
    profile::record_decline({setting, std::to_string(wide_rows), std::to_string(rows),
        explicit_rows ? profile::DeclineOrigin::conflict : profile::DeclineOrigin::backend, {}, unavailable}, std::cerr);
    return rows;
}

CohortRowOrder plan_cohort_row_order(std::span<const CohortRowPrefix> windows) {
    CohortRowOrder out;
    std::size_t physical = 0;
    for (const auto& w : windows) {
        if (w.active == 0U || w.active > w.physical)
            throw std::invalid_argument("cohort active rows must fit their window");
        physical += w.physical;
    }
    out.rows.reserve(physical);
    for (std::size_t member = 0; member < windows.size(); ++member)
        for (std::size_t row = 0; row < windows[member].active; ++row)
            out.rows.push_back({member, row});
    out.active = out.rows.size();
    for (std::size_t member = 0; member < windows.size(); ++member)
        for (std::size_t row = windows[member].active; row < windows[member].physical; ++row)
            out.rows.push_back({member, row});
    return out;
}

std::vector<CohortChunkPass> plan_cohort_chunk_passes(
    std::span<const std::size_t> chunk_sizes, std::span<const std::size_t> chunks_per_pass,
    std::size_t member_count) {
    if (chunk_sizes.empty() || member_count == 0U)
        throw std::invalid_argument("cohort passes need chunks and members");
    const std::size_t whole = chunk_sizes.size();
    if (chunks_per_pass.empty()) chunks_per_pass = std::span(&whole, 1U);
    std::vector<CohortChunkPass> out;
    out.reserve(chunks_per_pass.size());
    std::size_t chunk = 0, member = 0;
    for (const auto count : chunks_per_pass) {
        if (count == 0U || count > chunk_sizes.size() - chunk)
            throw std::invalid_argument("cohort pass exceeds its chunks");
        const auto first_member = member;
        for (const auto size : chunk_sizes.subspan(chunk, count)) {
            if (size == 0U || size > member_count - member)
                throw std::invalid_argument("cohort chunk exceeds its members");
            member += size;
        }
        out.push_back({chunk, count, first_member, member - first_member});
        chunk += count;
    }
    if (chunk != chunk_sizes.size() || member != member_count)
        throw std::invalid_argument("cohort passes must cover all chunks and members");
    return out;
}

}  // namespace strix::serve

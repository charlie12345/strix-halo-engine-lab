#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix {
// Sessions one wide cohort step may span (each with 2, 4 or 8 rows, at most 32 rows in all). Every wide launcher's
// segment table holds this many entries and the window admits a wide step only up to it, so a served joint group of
// 9..16 requests (kMtpJointGroupLanesMax) reads the weights once instead of throwing in the launcher.
inline constexpr std::uint32_t kCohortWideMaxSessions = 16U;

// The producer and combine may use different scopes. Order every detached
// producer before selecting the wide, chunk or member combine on their common stream.
template<class Owner, class Member, class MemberOwner, class Join>
void join_cohort_combine(std::span<Owner* const> primaries, std::span<Member> members,
                        std::uint32_t layer, MemberOwner member_owner, Join join) {
    for (auto* primary : primaries) if (primary) join(*primary, layer);
    for (auto& member : members) join(member_owner(member), layer);
}

struct CohortRowLaunch {
    std::size_t offset = 0;
    std::size_t rows = 0;
};
// For 0..32 rows; zero-row entries are unused. Split only if >=2 pad rows are saved to amortize extra launches.
constexpr std::array<CohortRowLaunch, 3> cohort_row_split(std::size_t count) {
    if (count > 32U) throw std::invalid_argument("cohort row split requires 0..32 rows");
    std::array<CohortRowLaunch, 3> plan{};
    if (count == 15U || count == 31U) {
        plan[0] = {0U, count + 1U};
        return plan;
    }
    std::size_t offset = 0;
    std::size_t launch = 0;
    while (count != 0U) {
        const auto rows = count >= 32U ? 32U : count >= 16U ? 16U : count >= 8U ? 8U : count;
        plan[launch++] = {offset, rows};
        offset += rows;
        count -= rows;
    }
    return plan;
}
// Served MTP cohort policy: <=8 rows -> default path, 9-15 -> wide R16 MoE,
// exactly 16 -> wide with project G=4. STRIX_COHORT_AUTO=0 restores the old defaults; explicit knobs win.
inline bool cohort_auto() {
    static const bool enabled = [] {
#if defined(_MSC_VER)
        char setting[3]{};
        std::size_t required = 0;
        if (getenv_s(&required, setting, sizeof(setting), "STRIX_COHORT_AUTO") != 0 || required == 0) return true;
        const char* value = setting;
#else
        const char* value = std::getenv("STRIX_COHORT_AUTO");
        if (!value) return true;
#endif
        return !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}
inline std::uint32_t cohort_step_rows() {
    static const std::uint32_t rows = [] {
#if defined(_MSC_VER)
        char setting[3]{};
        std::size_t required = 0;
        if (getenv_s(&required, setting, sizeof(setting), "STRIX_COHORT_STEP_ROWS") != 0 || required == 0)
            return cohort_auto() ? 16U : 8U;
        const char* value = setting;
#else
        const char* value = std::getenv("STRIX_COHORT_STEP_ROWS");
        if (!value) return cohort_auto() ? 16U : 8U;
#endif
        return std::string_view(value) == "16" ? 16U : 8U;
    }();
    return rows;
}
namespace detail {
// One process-wide setting, read once by the callers' statics (nullptr when unset).
inline const char* cohort_setting(const char* name, char (&buffer)[8]) {
#if defined(_MSC_VER)
    std::size_t required = 0;
    if (getenv_s(&required, buffer, sizeof(buffer), name) != 0 || required == 0) return nullptr;
    return buffer;
#else
    static_cast<void>(buffer);
    return std::getenv(name);
#endif
}
}
// The joint cycle's row budget (STRIX_COHORT_ROWS=16|32, default 32): every cohort route's cycle holds at most
// max(this, 2 * lanes) verify rows (the batch runner's joint cycle and the serve cohort route).
inline std::uint32_t cohort_joint_rows() {
    static const std::uint32_t rows = [] {
        char buffer[8]{};
        const char* value = detail::cohort_setting("STRIX_COHORT_ROWS", buffer);
        return value && std::atoi(value) == 16 ? 16U : 32U;
    }();
    return rows;
}
// The draft budget of a decoder that buys draft rows by price (the serve cohort route's max_draft_by_live): one
// widest cohort step (cohort_step_rows(), 16 by default), so from 5 live lanes on a round is one weight pass of the
// expert union instead of 2-4 steps; at most 4 lanes the table equals the joint budget's. STRIX_COHORT_ROWS set
// (16 | 32) overrides it (32 = the joint cycle's budget, the former table). The joint cycle keeps cohort_joint_rows().
inline std::uint32_t cohort_priced_rows() {
    static const std::uint32_t rows = [] {
        char buffer[8]{};
        if (detail::cohort_setting("STRIX_COHORT_ROWS", buffer)) return cohort_joint_rows();
        return cohort_step_rows();
    }();
    return rows;
}
// A budget group of at most 8 rows runs the default small plan (STRIX_COHORT_SMALL_DEFAULT=1|0, default cohort_auto()).
inline bool cohort_small_default() {
    static const bool enabled = [] {
        char buffer[8]{};
        const char* value = detail::cohort_setting("STRIX_COHORT_SMALL_DEFAULT", buffer);
        if (!value) return cohort_auto();
        return std::string_view(value) == "1";
    }();
    return enabled;
}
// Input is already in stable descending window order; a session is never split.
inline std::vector<std::vector<std::size_t>> cohort_step_plan(
    std::span<const std::uint32_t> rows, std::uint32_t cap) {
    std::vector<std::vector<std::size_t>> bins;
    std::vector<std::uint32_t> sums;
    for (std::size_t index = 0; index < rows.size(); ++index) {
        bool placed = false;
        for (std::size_t bin = 0; bin < bins.size(); ++bin) {
            if (sums[bin] + rows[index] <= cap) {
                bins[bin].push_back(index); sums[bin] += rows[index]; placed = true; break;
            }
        }
        if (!placed) { bins.push_back({index}); sums.push_back(rows[index]); }
    }
    std::vector<std::vector<std::size_t>> result;
    for (std::size_t bin = 0; bin < bins.size(); ++bin) {
        auto& entries = bins[bin];
        std::vector<std::size_t> tail;
        while (entries.size() >= 2U && sums[bin] != 4U && sums[bin] != 8U && sums[bin] != 16U) {
            tail.push_back(entries.back()); sums[bin] -= rows[entries.back()]; entries.pop_back();
        }
        result.push_back(entries);
        for (auto index = tail.rbegin(); index != tail.rend(); ++index) result.push_back({*index});
    }
    return result;
}

// The joint cycle's verify passes, shared by every cohort route of the engine (the batch runner's budget cohorts and
// the serve::CohortDecoder backend), so the two routes plan the same passes from the same windows.
//
// cohort_budget_groups: window rows in stable descending order, first-fit into groups of at most `budget` rows; a
// window of 0 rows joins no group (the caller runs it alone). Returns input indices per group, input order kept.
inline std::vector<std::vector<std::size_t>> cohort_budget_groups(std::span<const std::uint32_t> rows,
                                                                  std::uint32_t budget) {
    std::vector<std::vector<std::size_t>> groups;
    std::vector<std::uint32_t> sums;
    for (std::size_t index = 0; index < rows.size(); ++index) {
        if (!rows[index]) continue;
        bool placed = false;
        for (std::size_t g = 0; g < groups.size() && !placed; ++g)
            if (sums[g] + rows[index] <= budget) { groups[g].push_back(index); sums[g] += rows[index]; placed = true; }
        if (!placed) { groups.push_back({index}); sums.push_back(rows[index]); }
    }
    return groups;
}

// One step of a budget group: members (indices into the group's rows) and the idle prefix owner they share; a chunk
// of one, or of two or more without an idle owner (primary null), runs its members alone.
template <class Owner>
struct CohortStepChunk {
    std::vector<std::size_t> members;
    std::shared_ptr<Owner> primary;
};
// cohort_step_chunks: a group's rows (stable descending order, every entry > 0) binned into cohort steps of `step`
// rows (cohort_step_plan). owner(k, rows) is member k's prefix owner of `rows` rows (null: none). The owners the
// members verify with this cycle (owner(k, rows[k]), asked once per member in order) are busy; each chunk of two or
// more takes the first idle owner(k, min(total, owner_rows)) over the members in order.
template <class Owner, class OwnerOf>
std::vector<CohortStepChunk<Owner>> cohort_step_chunks(std::span<const std::uint32_t> rows, std::uint32_t step,
                                                       std::uint32_t owner_rows, OwnerOf&& owner) {
    std::vector<const Owner*> used;
    for (std::size_t k = 0; k < rows.size(); ++k) used.push_back(owner(k, rows[k]).get());
    std::vector<CohortStepChunk<Owner>> out;
    for (auto& indices : cohort_step_plan(rows, step)) {
        CohortStepChunk<Owner> chunk{std::move(indices), nullptr};
        if (chunk.members.size() >= 2U) {
            std::uint32_t total = 0;
            for (const auto j : chunk.members) total += rows[j];
            for (std::size_t k = 0; k < rows.size(); ++k) {
                auto o = owner(k, std::min(total, owner_rows));
                if (o && std::find(used.begin(), used.end(), o.get()) == used.end()) { chunk.primary = std::move(o); break; }
            }
            if (chunk.primary) used.push_back(chunk.primary.get());
        }
        out.push_back(std::move(chunk));
    }
    return out;
}

// The draft rows per lane by live lanes of a cohort route whose cycle holds `budget` rows on prefix owners of at most
// `owner_rows` rows. A shared step runs on an owner no member verifies with (cohort_step_chunks), so a lane that
// shares holds fewer rows than the largest owner: at n >= 2 live lanes a lane gets the largest power of two
// <= min(owner_rows / 2, budget / n) rows, alone (n = 1) up to owner_rows; minus its certain row. Entry n - 1 is the cap
// at n live lanes (serve::CohortConfig::max_draft_by_live), n = 1..max_lanes. Budget 8 gives {7, 3, 1, ...}.
inline std::vector<std::uint32_t> cohort_draft_rows_by_live(std::uint32_t budget, std::uint32_t owner_rows,
                                                            std::uint32_t max_lanes) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t live = 1; live <= std::max(max_lanes, 1U); ++live) {
        const std::uint32_t largest = live == 1U ? owner_rows : owner_rows / 2U;
        std::uint32_t rows = 1;
        while (rows * 2U <= largest && rows * 2U * live <= budget) rows *= 2U;
        out.push_back(rows - 1U);
    }
    return out;
}
}

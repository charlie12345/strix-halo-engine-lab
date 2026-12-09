// Host contract tests for QSA cache-only query skipping and terminal-layer QSA cone splitting
// (include/strix/qsa_cache_only.hpp).

#include "strix/qsa_cache_only.hpp"

#include <cstdint>
#include <cstdio>

namespace {
namespace qco = strix::qsa_cache_only;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

static_assert(qco::kAllInputMatrices == 0x1fU);
static_assert(qco::kCacheOnlyRequiredInputs == 0x1aU);
static_assert(qco::kCacheOnlySkippedInputs == 0x05U);
static_assert(qco::input_skip_mask(true, true) == qco::kCacheOnlySkippedInputs);
static_assert(qco::input_skip_mask(true, false) == 0U);
static_assert(qco::input_skip_mask(false, true) == 0U);
static_assert(qco::input_skip_mask(false, false) == 0U);

// Terminal-layer QSA cone split rows: both prefix [0, split) and tail [split, rows) must satisfy
// QSA prefill row admission (multiples of 8 and >= 16 rows).
static_assert(qco::terminal_cone_split_row(3472U, 3344U) == 3344U);
static_assert(qco::terminal_cone_split_row(8192U, 8064U) == 8064U);
static_assert(qco::terminal_cone_split_row(11664U, 11536U) == 11536U);
static_assert(qco::terminal_cone_split_row(16384U, 16256U) == 16256U);
static_assert(qco::terminal_cone_split_row(32U, 16U) == 16U);
// Tails < 16 (e.g. STRIX_PREFILL_FINAL_CONE_ROWS=8) or unaligned rows decline cleanly.
static_assert(qco::terminal_cone_split_row(32U, 24U) == 0U);
static_assert(qco::terminal_cone_split_row(24U, 16U) == 0U);
static_assert(qco::terminal_cone_split_row(16U, 8U) == 0U);
static_assert(qco::terminal_cone_split_row(128U, 0U) == 0U);
static_assert(qco::terminal_cone_split_row(128U, 128U) == 0U);
static_assert(qco::terminal_cone_split_row(132U, 120U) == 0U);
static_assert(qco::terminal_cone_split_row(128U, 100U) == 0U);
}  // namespace

int main() {
    expect(!qco::active, "cache_only thread-local starts inactive");
    {
        qco::Scope outer(true);
        expect(qco::active, "outer Scope(true) enables active");
        {
            qco::Scope inner(false);
            expect(!qco::active, "inner Scope(false) disables active for coned tail");
        }
        expect(qco::active, "outer Scope(true) restored after inner Scope exits");
    }
    expect(!qco::active, "cache_only thread-local restored after outer Scope exits");

    // Verify matrix partition covers exactly {index_q, index_k, q, k, v}.
    unsigned covered = 0U;
    for (unsigned m = 0U; m < 5U; ++m) {
        const unsigned bit = 1U << m;
        const bool required = (qco::kCacheOnlyRequiredInputs & bit) != 0U;
        const bool skipped = (qco::kCacheOnlySkippedInputs & bit) != 0U;
        expect(required != skipped, "every QSA input matrix is either required or skipped in cache_only mode");
        covered |= bit;
    }
    expect(covered == qco::kAllInputMatrices, "all 5 QSA input matrices accounted for");

    // Verify default-enabled query skip and terminal cone policies (no env overrides set).
    expect(qco::enabled(), "STRIX_QSA_CACHE_ONLY defaults on");
    expect(qco::skip_queries_enabled(), "STRIX_QSA_CACHE_ONLY_SKIP_Q defaults on");
    expect(qco::terminal_cone_enabled(), "STRIX_QSA_FINAL_CONE defaults on");
    expect(qco::active_input_skip_mask(true) == qco::kCacheOnlySkippedInputs &&
               qco::active_input_skip_mask(false) == 0U,
           "active_input_skip_mask skips Q and idxQ only on cache_only steps");

    if (failures != 0) return 1;
    std::puts("qsa cache_only tests PASS");
    return 0;
}

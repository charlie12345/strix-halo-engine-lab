#pragma once
// Prompt-time MTP (layer 45) teacher forcing: which stages a chunk's drafter pass runs. Host only (no HIP).
// One definition for the engine (engine_prefill.hip / engine_verify.hip), the route receipt
// (apps/glm_route_levers.hpp) and the host contract test (tests/glm_mtp_trim_cpu_tests.cpp).
//
// Layer 45 is a DSA layer (MLA latent + indexer keys; no KDA recurrence). A teacher-forced prompt row
// leaves two kinds of result:
//   * cache producers: eh_proj -> in_norm -> kv_a -> latent norm -> wk / gate -> dsa_append_rows (latent, index key,
//     index gate, pooled keys). These are the slot's layer-45 state, read by every later drafter step and serialized by
//     the state snapshot (for_each_state_region).
//   * the row output m_h (q path, indexer selection, sparse attention, o-proj, two all-reduces, router, MoE,
//     head_norm). No caller reads it for a prompt row: the vocabulary head never runs on prompt drafter rows, and the
//     terminal row is recomputed in full by the single-row seed (mtp(..., bootstrap)) which overwrites m_h.
// Trimmed, a prompt pass runs only the cache producers, with the same kernels on the same inputs, so the cached
// bits are unchanged; the full pass is kept for every row whose output is consumed (consumed_rows != 0, the
// decode drafter and verify replays never take this plan) and for paths without a cache-only DSA form (KV shard).
// The per-chunk flag readback and stream synchronization are deferred to the final head synchronization when
// nothing host-side borrowed by the pass can change before it (no provided embedding rows, the drafter input is
// the engine's own hidden buffer rather than the coherent seqpar gather, and a solo prompt; a grouped prompt keeps
// one flag per member).
//
// Opt-in: STRIX_GLM_PF_MTP_TRIM=1 (off by default until an interleaved silicon A/B). Both ranks must set the same
// value: the trimmed pass issues no collective, the full pass two.
#include "strix/env_flags.hpp"

namespace strix::glm::mtp_trim {

inline constexpr const char* kEnv = "STRIX_GLM_PF_MTP_TRIM";

// The switch's value form: only "1" turns it on (unset, empty, "0" or any other text keep the full pass).
inline bool requested_from(const char* raw) { return ::strix::envcfg::parse_flag(raw, false, ::strix::EnvFlagMatch::exact); }

// Process-wide request (read once).
inline bool requested() {
    static const bool on = ::strix::envcfg::flag("STRIX_GLM_PF_MTP_TRIM", false, ::strix::EnvFlagMatch::exact);
    return on;
}

struct Inputs {
    bool requested = false;       // STRIX_GLM_PF_MTP_TRIM=1
    bool prompt = false;          // prompt-time teacher forcing (pfc), not a decode drafter step or a verify replay
    unsigned consumed_rows = 0;   // rows of the pass whose m_h a caller reads (prompt passes: 0)
    bool cache_form = false;      // the PrefillPath has the cache-only DSA form for this layer's state
    bool embeds = false;          // provided embedding rows are spliced into the pass (host rows borrowed)
    bool borrowed_hidden = false; // the drafter input is the seqpar gather buffer, reused by the next piece's exchange
    bool grouped = false;         // a grouped prompt pass (one flag per member)
};

enum class Reason { off, decode, consumed, no_cache_form, trimmed };

struct Plan {
    bool cache_only = false;   // run only the cache producers (no q path, attention output, all-reduce, MoE)
    bool defer_flag = false;   // accumulate the flag in the prompt word; read it at the final head synchronization
    unsigned collectives = 2;  // all-reduces of the pass (both ranks must agree)
    Reason reason = Reason::off;
};

constexpr Plan plan(const Inputs& in) {
    Plan p;
    if (!in.requested) return p;
    if (!in.prompt) { p.reason = Reason::decode; return p; }
    if (in.consumed_rows != 0) { p.reason = Reason::consumed; return p; }
    if (!in.cache_form) { p.reason = Reason::no_cache_form; return p; }
    p.cache_only = true;
    p.collectives = 0;
    p.defer_flag = !in.embeds && !in.borrowed_hidden && !in.grouped;
    p.reason = Reason::trimmed;
    return p;
}

constexpr const char* reason_name(Reason r) {
    switch (r) {
        case Reason::off: return "off";
        case Reason::decode: return "decode";
        case Reason::consumed: return "consumed-rows";
        case Reason::no_cache_form: return "no-cache-form";
        case Reason::trimmed: return "trimmed";
    }
    return "?";
}

}  // namespace strix::glm::mtp_trim

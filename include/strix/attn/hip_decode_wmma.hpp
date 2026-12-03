#pragma once

#include "strix/engine_profile.hpp"
#include "strix/kv_storage.hpp"

namespace strix::attn {

struct HipDecodeWmma {
    static constexpr unsigned panel_queries = 16U;
    static constexpr unsigned query_pack = 2U * panel_queries;
    static constexpr auto identity = "attn.hip.decode-wmma-bq32@3";
    static constexpr unsigned min_decode_keys = 2048U;

    bool enabled = false;
    bool independent_rows = false;
    unsigned max_window_rows = 0U;  // Zero when the launch only knows its total row count.

    [[nodiscard]] static constexpr HipDecodeWmma resolve(profile::Name tier, std::string_view arch, bool trial) {
        return {(tier == profile::Name::fast || tier == profile::Name::turbo) && arch == "gfx1151" && trial};
    }

    [[nodiscard]] constexpr bool admits(kv::Form form) const {
        return enabled && (form == kv::Form::bf16 || form == kv::Form::int8_token);
    }

    [[nodiscard]] constexpr HipDecodeWmma for_decode(bool decoding, bool independent = false) const {
        return {enabled && decoding, independent};
    }

    // A verified row can reuse the same keys even in a short context.
    // For ordinary one-row decode, reserve the trial for long key spans.
    // Independent queries share no window: each one packs as a single row.
    [[nodiscard]] constexpr HipDecodeWmma for_window(unsigned rows, unsigned visible_keys) const {
        auto result = *this;
        result.max_window_rows = independent_rows ? 1U : rows;
        result.enabled = enabled && (result.max_window_rows > 1U || visible_keys >= min_decode_keys);
        return result;
    }
};

inline constexpr profile::Lever kHipDecodeWmmaLever{
    .name = HipDecodeWmma::identity, .env = "STRIX_HIP_DECODE_WMMA", .option = "",
    .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .runnable = {false, true, false, true}, .target = "1", .off = "0",
    .source = "HIP gfx1151 prepared decode and verify, BF16 or token-scaled INT8 KV. Explicit FAST/TURBO trial pending Gate v2 and timing.",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", HipDecodeWmma::identity}}}, .env_flag_match = EnvFlagMatch::exact,
    .omit_builtin_ladder = true,
};

} // namespace strix::attn

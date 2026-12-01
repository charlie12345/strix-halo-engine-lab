#pragma once

#include "strix/env_flags.hpp"
#include "strix/engine_profile.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/token_sampling_device.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::serve {

// A device CDF can move a boundary relative to the CPU CDF. Admit that
// numerical change only in a FAST or TURBO qualification run.
[[nodiscard]] inline bool device_sampled_windows_candidate(profile::Name tier) {
    return (tier == profile::Name::fast || tier == profile::Name::turbo) &&
        envcfg::flag("STRIX_SERVE_DEVICE_SAMPLED_WINDOWS", false);
}

// The engine supplies the first device score row of each physical window.
// A null score row, or a request that needs the host sampler, keeps its old path.
template <class GetSampler, class ScoreRows>
void sample_device_windows(GetSampler get_sampler, std::span<CohortSampleWindow> requests,
    ScoreRows score_rows, std::size_t pitch, std::uint32_t vocabulary, bool allow_rejection, void* stream) {
    std::vector<std::size_t> indices;
    std::vector<const float*> scores;
    std::size_t total = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        auto& w = requests[i];
        w.result = {};
        const auto rows = w.drafts.size() + 1U;
        if (!w.sampler || !device_token_sampling_enabled(w.sampler->policy()) || w.sampler->rng_digest() ||
            w.sampler->options().force_reject_row != TokenSamplerOptions::forced_rejection_off ||
            (!allow_rejection && rows > 1U && !w.sampler->coupled()) || rows > spec::sampled_window_max_rows ||
            w.stop.size() > spec::sampled_window_max_stops || rows > spec::sampled_window_batch_max_rows - total ||
            std::ranges::any_of(w.drafts, [vocabulary](auto token) { return token >= vocabulary; }))
            continue;
        const auto* logits = score_rows(w.lane, rows);
        if (!logits) continue;
        indices.push_back(i);
        scores.push_back(logits);
        total += rows;
    }
    if (indices.empty()) return;

    std::vector<DeviceSampleRow> score(total);
    std::vector<TokenDraft> proposals(total - indices.size());
    std::vector<DeviceSampleWindow> windows;
    windows.reserve(indices.size());
    std::size_t base = 0, proposal = 0;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto& w = requests[indices[i]];
        const auto count = w.drafts.size() + 1U;
        auto rows = std::span(score).subspan(base, count);
        for (std::size_t row = 0; row < count; ++row) {
            const auto* logits = scores[i] + row * pitch;
            const auto position = w.position + row;
            auto& out = rows[row];
            out = {{{}, reinterpret_cast<std::uintptr_t>(logits), sizeof(float) * std::uint64_t{vocabulary}, 0U}, position};
            if (row < w.drafts.size()) {
                auto& draft = proposals[proposal++];
                draft.position = position;
                draft.token = w.drafts[row];
                out.draft = &draft;
            }
        }
        windows.push_back({{w.sampler, rows}, w.stop});
        base += count;
    }
    std::vector<spec::SampledWindowResult> results(windows.size());
    get_sampler().decide_windows(windows, results, stream);
    for (std::size_t i = 0; i < indices.size(); ++i) requests[indices[i]].result = results[i];
}

}  // namespace strix::serve

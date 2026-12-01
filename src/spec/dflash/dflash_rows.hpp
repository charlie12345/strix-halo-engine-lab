#pragma once

// Block-diffusion drafter (the DFlash family): the per-element row functors of the device forward (grouped two-tap
// convolution, embedding rows, residual, canonical top-k of the target logits, selector edge scores and greedy path).
// Home: shared (strix::spec::dflash::row_ops), host + device: the device forward (spec/dflash_resident.hpp) launches them
// through core::pointwise::elements, the host test (tests/spec_dflash_rows_tests.cpp) runs the same bodies on the CPU
// against the host reference's order.

#include "dflash_math.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/exec/draft_graph.hpp"
#include "strix/spec/draft/pick_confidence.hpp"
#include "strix/token_sampling_device.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_DFLASH_HD __host__ __device__
#else
#define STRIX_DFLASH_HD
#endif

namespace strix::spec::dflash::row_ops {

inline constexpr unsigned kMaxTopK = resident_draft_max_support;
inline constexpr unsigned kTopChunks = 1024U;  // first top-k stage: interleaved chunks per row (coalesced reads)

STRIX_DFLASH_HD inline bool finite(float value) {
    return value - value == 0.0F;
}

STRIX_DFLASH_HD inline void reject(unsigned* failure) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    atomicOr(failure, 1U);
#else
    *failure |= 1U;
#endif
}

struct WidenGraphTaps {
    const exec::DraftGraphInput* input;
    float* output;
    unsigned width;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = i / width;
        output[i] = row < input->tap_rows
            ? row_ops::decode_bf16(input->taps[std::size_t{input->tap_begin} * width + i]) : 0.0F;
    }
};

// Context padding never writes the ring, even across a wrap. A null count
// means every row of the query block is live.
struct StoreIndirectKv {
    const float* keys;
    const float* values;
    std::uint16_t* key_cache;
    std::uint16_t* value_cache;
    const std::uint32_t* first;
    const unsigned* live_rows;
    unsigned width;
    unsigned slots;
    unsigned* failure;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = i / width;
        if (live_rows && row >= *live_rows) return;
        namespace cache = attn::cache_rows;
        const auto dst = cache::row_offset({width, slots}, std::uint64_t{*first} + row) + i % width;
        const auto k = cache::encode(keys[i]);
        const auto v = cache::encode(values[i]);
        key_cache[dst] = k;
        value_cache[dst] = v;
        if (failure && (!cache::finite(keys[i]) || !cache::finite(values[i]) ||
                        !cache::finite(k) || !cache::finite(v))) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            atomicOr(failure, 1U);
#else
            *failure |= 1U;
#endif
        }
    }
};

template <class Row, class Input>
struct AtResidentAnchor {
    Row row;
    const Input* input;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        auto body = row;
        body.anchor = input->anchor;
        body(i);
    }
};

// Canonical order of the top-k: larger value first, then the lower id (-0 == +0; NaN never enters).
STRIX_DFLASH_HD inline bool better(float a, std::uint32_t ia, float b, std::uint32_t ib) {
    return a > b || (a == b && ia < ib);
}

// A descending radix key for the same finite-value order. Signed zeros
// are canonical, and lower IDs sort first inside an equal value bucket.
// Zero is reserved for padding and non-finite candidates.
STRIX_DFLASH_HD inline std::uint64_t rank_key(float value, std::uint32_t id) {
    std::uint32_t bits = weight::scalar_float::f2u(value);
    const auto magnitude = bits & 0x7fffffffU;
    if (magnitude >= 0x7f800000U) return 0U;
    if (magnitude == 0U) bits = 0U;
    const auto ordered = (bits & 0x80000000U) != 0U ? ~bits : bits ^ 0x80000000U;
    return (std::uint64_t{ordered} << 32U) | ~id;
}

STRIX_DFLASH_HD inline std::uint32_t rank_id(std::uint64_t key) {
    return ~static_cast<std::uint32_t>(key);
}

STRIX_DFLASH_HD inline float rank_value(std::uint64_t key) {
    if (key == 0U) return -std::numeric_limits<float>::infinity();
    const auto ordered = static_cast<std::uint32_t>(key >> 32U);
    return weight::scalar_float::u2f((ordered & 0x80000000U) != 0U ? ordered ^ 0x80000000U : ~ordered);
}

template <unsigned K>
struct TopList {
    float value[K];
    std::uint32_t id[K];
    STRIX_DFLASH_HD void clear() {
        for (unsigned i = 0; i < K; ++i) {
            value[i] = -std::numeric_limits<float>::infinity();
            id[i] = 0xffffffffU;
        }
    }
    STRIX_DFLASH_HD void offer(float v, std::uint32_t token, unsigned k) {
        if (!better(v, token, value[k - 1U], id[k - 1U])) return;
        unsigned at = k - 1U;
        while (at > 0U && better(v, token, value[at - 1U], id[at - 1U])) {
            value[at] = value[at - 1U];
            id[at] = id[at - 1U];
            --at;
        }
        value[at] = v;
        id[at] = token;
    }
};

// Stage 1: thread (row, c) keeps the top-k of logits[row][c + i * kTopChunks] (coalesced across c).
struct TopChunks {
    const float* logits;   // [rows][vocab]
    unsigned vocab, k;
    float* values;         // [rows][kTopChunks][k]
    std::uint32_t* ids;
    unsigned* failure;     // raised on a non-finite logit
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / kTopChunks), chunk = static_cast<unsigned>(i % kTopChunks);
        TopList<kMaxTopK> list;
        list.clear();
        const float* in = logits + std::size_t{row} * vocab;
        bool bad = false;
        for (std::size_t j = chunk; j < vocab; j += kTopChunks) {
            const float v = in[j];
            if (!finite(v)) { bad = true; continue; }
            list.offer(v, static_cast<std::uint32_t>(j), k);
        }
        if (bad) reject(failure);
        const auto base = (std::size_t{row} * kTopChunks + chunk) * k;
        for (unsigned j = 0; j < k; ++j) {
            values[base + j] = list.value[j];
            ids[base + j] = list.id[j];
        }
    }
};

// Merge stage: thread (row, m) merges `fan` consecutive lists of k (row has `lists` lists) into one list of k.
struct MergeTop {
    const float* in_values;
    const std::uint32_t* in_ids;
    unsigned lists, fan, k;
    float* out_values;
    std::uint32_t* out_ids;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto outs = lists / fan;
        const auto row = static_cast<unsigned>(i / outs), m = static_cast<unsigned>(i % outs);
        TopList<kMaxTopK> list;
        list.clear();
        const auto first = (std::size_t{row} * lists + std::size_t{m} * fan) * k;
        for (unsigned j = 0; j < fan * k; ++j) list.offer(in_values[first + j], in_ids[first + j], k);
        const auto base = (std::size_t{row} * outs + m) * k;
        for (unsigned j = 0; j < k; ++j) {
            out_values[base + j] = list.value[j];
            out_ids[base + j] = list.id[j];
        }
    }
};

// Embedding rows of the block: row 0 the anchor, the others the fill token (BF16 table rows widened).
struct EmbedBlock {
    const std::uint16_t* table;  // [vocab][width] BF16
    std::uint32_t anchor, fill;
    unsigned width;
    float* output;               // [rows][width]
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto r = static_cast<unsigned>(i / width), c = static_cast<unsigned>(i % width);
        output[i] = decode_bf16(table[std::size_t{r == 0U ? anchor : fill} * width + c]);
    }
};

struct AddRound {
    float* x;
    const float* branch;
    STRIX_DFLASH_HD void operator()(std::size_t i) const { x[i] = bf16_round(x[i] + branch[i]); }
};

// Selector edge scores s[j][p][c] = cap(unary[j][c] + sum_q pred[prev][q] h[j][q] succ[cand[j][c]][q]),
// prev = the anchor at step 0 (p = 0 only), else cand[j - 1][p].
struct EdgeScores {
    const float* unary;               // [k][K]
    const std::uint32_t* cand;        // [k][K]
    const float* hidden;              // [k][rank]
    const std::uint16_t* pred;        // [vocab][rank] BF16
    const std::uint16_t* succ;        // [vocab][rank] BF16
    std::uint32_t anchor, vocab;
    unsigned K, rank;
    float softcap;
    bool cap_before;
    float* scores;                    // [k][K][K]
    unsigned* failure;
    STRIX_DFLASH_HD void operator()(std::size_t i) const {
        const auto c = static_cast<unsigned>(i % K), p = static_cast<unsigned>((i / K) % K), j = static_cast<unsigned>(i / (K * K));
        if (j == 0U && p != 0U) {
            scores[i] = -std::numeric_limits<float>::infinity();
            return;
        }
        const std::uint32_t prev = j == 0U ? (anchor < vocab ? anchor : vocab - 1U) : cand[std::size_t{j - 1U} * K + p];
        const std::uint32_t next = cand[std::size_t{j} * K + c];
        // A non-finite head row may leave holes in its top-k. Never use the
        // sentinel id (or an invalid predecessor) to address the codebooks.
        if (prev >= vocab || next >= vocab) {
            reject(failure);
            scores[i] = -std::numeric_limits<float>::infinity();
            return;
        }
        const std::uint16_t* a = pred + std::size_t{prev} * rank;
        const std::uint16_t* b = succ + std::size_t{next} * rank;
        const float* h = hidden + std::size_t{j} * rank;
        const float dot = ordered_dot(rank, [&](unsigned q) {
            return (decode_bf16(a[q]) * h[q]) * decode_bf16(b[q]);
        });
        float u = unary[std::size_t{j} * K + c];
        if (softcap > 0.0F && cap_before) u = softcap * std::tanh(u / softcap);
        float e = u + dot;
        if (!finite(e)) reject(failure);
        if (softcap > 0.0F && !cap_before) e = softcap * std::tanh(e / softcap);
        scores[i] = e;
    }
};

// Greedy path over the edge scores (one thread): the argmax per step from the chosen predecessor (ties: lower index).
// Without a selector (K = 1 candidates per row) it is the per-row argmax.
struct GreedyPath {
    const float* scores;           // [k][K][K]
    const std::uint32_t* cand;     // [k][K]
    unsigned steps, K;
    std::uint32_t* picks;          // [k] token ids
    float* confidence = nullptr;   // optional [k]: softmax of the chosen option over its K edge scores
    STRIX_DFLASH_HD void operator()(std::size_t) const {
        unsigned prev = 0U;
        for (unsigned j = 0; j < steps; ++j) {
            const float* row = scores + (std::size_t{j} * K + (j == 0U ? 0U : prev)) * K;
            unsigned best = 0U;
            for (unsigned c = 1; c < K; ++c)
                if (row[c] > row[best]) best = c;
            prev = best;
            picks[j] = cand[std::size_t{j} * K + best];
            if (confidence) confidence[j] = ::strix::spec::pick_confidence::candidate_confidence(row, K, best);
        }
    }
};

// Sample in selector order, then store the complete q in token order for the
// target's residual search. The chosen column conditions the next edge row.
struct SamplePath {
    const float* scores;            // [steps][K][K]
    const std::uint32_t* candidates; // [steps][K]
    unsigned steps, K, vocabulary;
    double temperature;
    bool coupled, argmax;
    const exec::ResidentDraftVerifyInput* input;
    std::uint32_t* picks;           // [steps]
    std::uint32_t* tokens;          // [steps][K]
    double* probabilities;         // [steps][K]
    ResidentTokenDraftBatch* batch;
    unsigned* failure;

    STRIX_DFLASH_HD void operator()(std::size_t) const {
        *batch = {};
        if (*failure != 0U) return;
        if (steps == 0U || steps >= exec::kResidentDraftVerifyRows || steps >= exec::resident_draft_verify_room(*input) ||
            K == 0U || K > kMaxTopK || !(temperature > 0.0 && temperature <= std::numeric_limits<double>::max())) {
            *failure = 1U;
            return;
        }
        unsigned previous = 0U;
        for (unsigned row = 0U; row < steps; ++row) {
            const auto begin = std::size_t{row} * K;
            const float* edge = scores + (begin + previous) * K;
            double mass[kMaxTopK];
            double maximum = -std::numeric_limits<double>::infinity();
            unsigned best = 0U;
            for (unsigned col = 0U; col < K; ++col) {
                const double scaled = static_cast<double>(edge[col]) / temperature;
                if (!(scaled - scaled == 0.0)) {
                    *failure = 1U;
                    return;
                }
                if (scaled > maximum) {
                    maximum = scaled;
                    best = col;
                }
                mass[col] = scaled;
            }
            double sum = 0.0;
            for (unsigned col = 0U; col < K; ++col) {
                mass[col] = argmax ? static_cast<double>(col == best) : std::exp(mass[col] - maximum);
                sum += mass[col];
            }
            const auto position = std::uint64_t{input->frontier} + row + 1U;
            const auto draw = speculation_rng_detail::uniform(input->rng_key, position, coupled ?
                SpeculationRandomDrawClass::serial_target : SpeculationRandomDrawClass::draft_proposal);
            double cumulative = 0.0;
            unsigned chosen = K;
            unsigned last = best;
            for (unsigned col = 0U; col < K; ++col) {
                mass[col] /= sum;
                if (mass[col] > 0.0) last = col;
                cumulative += mass[col];
                if (chosen == K && draw < cumulative) chosen = col;

                const auto id = candidates[begin + col];
                unsigned at = col;
                while (at > 0U && tokens[begin + at - 1U] > id) {
                    tokens[begin + at] = tokens[begin + at - 1U];
                    probabilities[begin + at] = probabilities[begin + at - 1U];
                    --at;
                }
                tokens[begin + at] = id;
                probabilities[begin + at] = mass[col];
            }
            previous = chosen != K ? chosen : last;
            const auto token = candidates[begin + previous];
            auto& draft = batch->rows[row];
            draft = {position, token, {tokens + begin, probabilities + begin, K}};
            if (!valid_resident_token_draft(draft, position, vocabulary)) {
                *failure = 1U;
                return;
            }
            picks[row] = token;
        }
        batch->lease = input->lease;
        batch->count = steps;
    }
};

}  // namespace strix::spec::dflash::row_ops

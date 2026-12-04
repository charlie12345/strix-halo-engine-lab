#pragma once
// In-service determinism trace of the fixed WMMA dense identity (STRIX_HIP_BF16_FIXED_TRACE, default off).
//
// The fixed identity promises that a row's stored bits depend only on that row's input and the weights, never on the
// live width, the placement, the stream or what runs beside it. A device fixture proves that for the shapes it
// replays; this trace checks it for every call a server actually makes. Each traced call writes one record per
// (member projection, row): the digest of the input row before and after the call and the digest of the stored
// output row. analyze_bf16_fixed_trace then names the first call that breaks the promise:
//   race  - the input row changed while the call ran (another stream wrote it);
//   nondet - the same weights and input row at the same width stored different bits;
//   width  - the same weights and input row at a different width stored different bits.
// Several runs' records may be analysed together (run-to-run). Backend-neutral: the device side
// (bf16_fixed_trace_hip.hpp) computes the same row_digest as the host reference below.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_FIXED_TRACE_HD __host__ __device__
#else
#define STRIX_FIXED_TRACE_HD
#endif

namespace strix::core::fixed_trace {

inline constexpr std::uint32_t kRecordMagic = 0x54464231U;  // "1BFT": the record's output digest is stored
inline constexpr unsigned kMaxMembers = 8U;
inline constexpr char kFileMagic[8] = {'S', 'B', 'F', 'T', '0', '0', '0', '1'};

// One (call, member, row). Ordinals are per process in first-seen order (for printing); runs are matched on
// weights_digest, so records of two runs compare even when allocations or first-seen order differ.
struct Record {
    std::uint32_t magic;      // kRecordMagic once the output digest is stored
    std::uint32_t call;       // host enqueue ordinal (capture order for a captured call)
    std::uint32_t weights;    // weights ordinal
    std::uint32_t stream;     // stream ordinal
    std::uint32_t K;
    std::uint32_t N;
    std::uint32_t M;
    std::uint32_t row;
    std::uint32_t member;
    std::uint32_t pitch;      // weight row bytes
    std::uint32_t align;      // input address modulo 256
    std::uint32_t placement;  // core::Bf16FixedPlacement
    std::uint64_t in_pre;
    std::uint64_t in_post;
    std::uint64_t out;
    std::uint64_t weights_digest;  // row_digest of weight row 0 (K / 2 words): the identity two runs share
};
static_assert(sizeof(Record) == 80U);

// splitmix64 finaliser of (word, position): the row digest is the wrapping sum over positions, so any parallel
// partition of the row sums to the same value.
[[nodiscard]] STRIX_FIXED_TRACE_HD constexpr std::uint64_t mix(std::uint32_t word, std::uint64_t position) noexcept {
    std::uint64_t z = (static_cast<std::uint64_t>(word) | (position << 32U)) + 0x9E3779B97F4A7C15ULL * (position + 1U);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

[[nodiscard]] constexpr std::uint64_t row_digest(std::span<const std::uint32_t> words) noexcept {
    std::uint64_t sum = 0U;
    for (std::size_t i = 0; i < words.size(); ++i) sum += mix(words[i], i);
    return sum;
}

enum class FindingKind : unsigned char { race, nondet, width };

struct Finding {
    FindingKind kind;
    Record first;   // the earlier record of the key (race: the record itself)
    Record second;  // the conflicting record (race: same as first)
    std::size_t first_index;   // positions in the analysed span (to name the run of each)
    std::size_t second_index;
};

struct Verdict {
    std::size_t records = 0;
    std::size_t incomplete = 0;  // reserved but the output digest never landed (in flight at exit / dropped)
    std::size_t keys = 0;        // distinct (weights, K, N, pitch, input row) keys
    std::size_t race = 0, nondet = 0, width = 0;
    std::vector<Finding> findings;  // at most max_findings, in record order

    [[nodiscard]] bool clean() const noexcept { return race == 0U && nondet == 0U && width == 0U; }
};

[[nodiscard]] inline Verdict analyze(std::span<const Record> records, std::size_t max_findings = 32U) {
    struct Key {
        std::uint64_t weights;
        std::uint32_t K, N, pitch;
        std::uint64_t input;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return static_cast<std::size_t>(k.weights ^ mix(k.K, k.N) ^ mix(k.pitch, k.input));
        }
    };
    Verdict verdict;
    std::unordered_map<Key, std::size_t, KeyHash> first;
    const auto note = [&](FindingKind kind, std::size_t a, std::size_t b) {
        auto& count = kind == FindingKind::race ? verdict.race : kind == FindingKind::nondet ? verdict.nondet : verdict.width;
        ++count;
        if (verdict.findings.size() < max_findings) verdict.findings.push_back({kind, records[a], records[b], a, b});
    };
    for (std::size_t index = 0; index < records.size(); ++index) {
        const auto& record = records[index];
        if (record.magic != kRecordMagic) {
            ++verdict.incomplete;
            continue;
        }
        ++verdict.records;
        if (record.in_pre != record.in_post) note(FindingKind::race, index, index);
        const Key key{record.weights_digest, record.K, record.N, record.pitch, record.in_post};
        const auto [it, inserted] = first.try_emplace(key, index);
        if (inserted) continue;
        const auto& earlier = records[it->second];
        if (earlier.out == record.out) continue;
        note(earlier.M == record.M ? FindingKind::nondet : FindingKind::width, it->second, index);
    }
    verdict.keys = first.size();
    return verdict;
}

// File: kFileMagic, u32 record size, u32 reserved, u64 count, then count records (host byte order).
[[nodiscard]] inline std::vector<unsigned char> serialize(std::span<const Record> records) {
    std::vector<unsigned char> bytes(24U + records.size_bytes());
    const std::uint32_t size = sizeof(Record), reserved = 0U;
    const std::uint64_t count = records.size();
    std::memcpy(bytes.data(), kFileMagic, 8U);
    std::memcpy(bytes.data() + 8U, &size, 4U);
    std::memcpy(bytes.data() + 12U, &reserved, 4U);
    std::memcpy(bytes.data() + 16U, &count, 8U);
    if (!records.empty()) std::memcpy(bytes.data() + 24U, records.data(), records.size_bytes());
    return bytes;
}

[[nodiscard]] inline std::optional<std::vector<Record>> parse(std::span<const unsigned char> bytes) {
    if (bytes.size() < 24U || std::memcmp(bytes.data(), kFileMagic, 8U) != 0) return std::nullopt;
    std::uint32_t size = 0U;
    std::uint64_t count = 0U;
    std::memcpy(&size, bytes.data() + 8U, 4U);
    std::memcpy(&count, bytes.data() + 16U, 8U);
    if (size != sizeof(Record) || count > (bytes.size() - 24U) / sizeof(Record) ||
        bytes.size() != 24U + count * sizeof(Record))
        return std::nullopt;
    std::vector<Record> records(static_cast<std::size_t>(count));
    if (count != 0U) std::memcpy(records.data(), bytes.data() + 24U, records.size() * sizeof(Record));
    return records;
}

[[nodiscard]] constexpr const char* kind_name(FindingKind kind) noexcept {
    return kind == FindingKind::race ? "race" : kind == FindingKind::nondet ? "nondet" : "width";
}

}  // namespace strix::core::fixed_trace

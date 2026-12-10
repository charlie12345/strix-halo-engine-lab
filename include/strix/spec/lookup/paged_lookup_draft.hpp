#pragma once
// Decode binding of the paged-history trigram lookup drafter (paged-trigram-lookup-v1): the proposal source a
// speculative decode loop asks before its neural drafter. One owner for a single stream and for a served cohort; each
// request holds one slot. Home: shared (strix::lookup::paged_engine), host, backend-neutral. The device images and the
// launches are a DraftDevice (HIP: src/spec/mtp/hip/hip_mtp_paged_lookup.hip over paged_lookup_engine_hip.hpp).
//
// EXACT in the emitted ids: a proposal is a draft. The target verifies every row, so the ids equal lookup off; only
// the number of neural drafter passes and the verify width change.
//
// Round of a slot (the history contract of paged_lookup_engine_adapter.hpp):
//   prefetch(lanes)             optional, a cohort: ONE device query for every lane of the round (copy cap of the
//                               cohort width). Each lane's propose() of the same round then reads its row.
//   propose(slot, pending, ..)  the lane's proposal at min(room, copy cap); empty when the lane has no room, a
//                               higher-priority source already drafted, the slot dropped tokens, or nothing matched.
//   finish(slot, pending, out)  the verified outputs: the anchor and every output but the last join the history. The
//                               host owner appends them; the device append of the same tokens is queued and launched,
//                               every lane in one launch, before the next query. The history itself is never uploaded
//                               again: a decode round moves at most `commit_stride` fresh ids per lane to the device.
//   cancel(slot)                the round emitted nothing (selection failure, a failed cycle): nothing is committed.
//
// A device call that fails retires the device for the rest of the owner's life (one stderr line): the host statement,
// which the device images equal byte for byte, serves every later round. Emitted ids cannot change either way.
//
// check_oracle (diagnostic): every device proposal is compared with the host statement of the same query; a
// difference is counted and the host row is used.
//
// All calls are externally serialized (one decode thread, or the cohort's round loop).
#include "strix/spec/lookup/paged_lookup_engine_adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::lookup::paged_engine {

// Tokens the host adapter appended for one slot, in order.
struct LaneTokens {
    std::uint32_t slot = 0;
    std::span<const std::uint32_t> tokens{};
};

// The device seam. Every call returns false on a device error (the owner then retires the device).
class DraftDevice {
public:
    virtual ~DraftDevice() = default;
    // Tokens one lane may commit in one commit() call.
    [[nodiscard]] virtual std::uint32_t commit_stride() const noexcept = 0;
    // The host images of one open slot, whole (open, rewind).
    [[nodiscard]] virtual bool upload(const PagedLookupEngineAdapter& adapter, std::uint32_t slot) = 0;
    // The tokens the host adapter appended, per lane (distinct slots, each at most commit_stride()).
    [[nodiscard]] virtual bool commit(const PagedLookupEngineAdapter& adapter, std::span<const LaneTokens> lanes) = 0;
    // One query for every lane (distinct slots); proposals[l] is lane l's row at min(room, copy_cap(lanes)).
    [[nodiscard]] virtual bool query(std::span<const Lane> lanes, std::span<paged::Proposal> proposals) = 0;
};

struct DraftStats {
    std::uint64_t probes = 0, hits = 0;                     // lane queries answered / with a proposal
    std::uint64_t no_room = 0, priority = 0, lossy = 0;     // declined before a query
    std::uint64_t proposed = 0, verified = 0, accepted = 0, cancelled = 0;  // draft tokens / cancelled rounds
    std::uint64_t committed = 0;                            // history tokens appended (prompt included)
    std::uint64_t device_queries = 0, device_query_lanes = 0, prefetch_rounds = 0, prefetch_used = 0;
    std::uint64_t device_commits = 0, device_commit_tokens = 0, device_uploads = 0, device_faults = 0;
    std::uint64_t oracle_checks = 0, oracle_mismatches = 0;
    double probe_ms = 0.0, commit_ms = 0.0;
};

class PagedLookupDraft {
public:
    struct Options {
        Config config{};
        std::uint32_t vocab = 0;     // proposals naming an id at or past it are dropped (0: unchecked)
        bool check_oracle = false;
    };

    explicit PagedLookupDraft(const Options& options, std::unique_ptr<DraftDevice> device = nullptr)
        : options_(options), adapter_(options.config), device_(std::move(device)),
          rows_(options.config.slots), prefetched_(options.config.slots) {
        if (device_ && device_->commit_stride() == 0U)
            throw std::invalid_argument("paged lookup draft: device commit stride");
    }

    [[nodiscard]] const PagedLookupEngineAdapter& adapter() const noexcept { return adapter_; }
    [[nodiscard]] const DraftStats& stats() const noexcept { return stats_; }
    [[nodiscard]] bool device_bound() const noexcept { return device_ != nullptr; }
    [[nodiscard]] bool device_live() const noexcept { return device_ != nullptr && !device_failed_; }
    [[nodiscard]] std::uint32_t slots() const noexcept { return options_.config.slots; }
    [[nodiscard]] static constexpr std::string_view identity() noexcept { return device_paged_lookup_identity; }

    // ---- slot lifecycle ---------------------------------------------------------------------------------------------
    // The lowest free slot with `prompt` as its history; nullopt when every slot is taken (the request then drafts
    // without the lookup). A prompt longer than the slot capacity leaves the slot not proposing (adapter contract).
    [[nodiscard]] std::optional<std::uint32_t> open(std::span<const std::uint32_t> prompt) {
        for (std::uint32_t slot = 0; slot < slots(); ++slot) {
            if (adapter_.is_open(slot)) continue;
            flush();  // queued commits name other slots; keep the device order: their appends, then this upload
            adapter_.open(slot);
            stats_.committed += adapter_.commit(slot, prompt);
            rows_[slot] = 0U;
            prefetched_[slot].reset();
            upload(slot);
            return slot;
        }
        return std::nullopt;
    }
    void close(std::uint32_t slot) {
        drop_queued(slot);
        prefetched_.at(slot).reset();
        adapter_.close(slot);
    }
    // Keep the first `consumed` tokens (a restored shorter prefix): host rebuild, then the slot is uploaded whole.
    void rewind(std::uint32_t slot, std::uint32_t consumed) {
        drop_queued(slot);
        prefetched_.at(slot).reset();
        adapter_.rewind(slot, consumed);
        upload(slot);
    }

    // ---- the round --------------------------------------------------------------------------------------------------
    // One device query for the lanes of a cohort round. Lanes name distinct open slots; `room` is each lane's
    // lane_room() bound (propose() clips to the room the lane really has). More than paged::kMaxLanes is ignored
    // (the lanes then query one by one). Without a live device this is a no-op: the host statement needs no batch.
    void prefetch(std::span<const Lane> lanes) {
        for (auto& row : prefetched_) row.reset();
        if (!device_live() || lanes.size() < 2U || lanes.size() > paged::kMaxLanes) return;
        for (const auto& lane : lanes)
            if (!adapter_.proposing(lane.slot)) return;  // a closed or lossy slot: no batch this round
        flush();
        if (!device_live()) return;
        std::vector<paged::Proposal> proposals(lanes.size());
        const auto start = Clock::now();
        if (!device_->query(lanes, proposals)) {
            fault("query");
            return;
        }
        stats_.probe_ms += ms_since(start);
        ++stats_.device_queries;
        ++stats_.prefetch_rounds;
        stats_.device_query_lanes += lanes.size();
        const std::uint32_t cap = paged::copy_cap(static_cast<std::uint32_t>(lanes.size()));
        for (std::size_t l = 0; l < lanes.size(); ++l)
            prefetched_[lanes[l].slot] = Prefetched{lanes[l].pending, std::min(lanes[l].room, cap),
                adapter_.consumed(lanes[l].slot), cap, proposals[l]};
    }

    // The lane's proposal. `round_lanes`: lanes of the round the slot verifies in (the cohort copy cap applies:
    // 15 tokens up to 4 lanes, 7 beyond). `priority`: another source already drafted for this cycle.
    [[nodiscard]] paged::Proposal propose(std::uint32_t slot, std::uint32_t pending, std::uint32_t room,
        std::span<const std::uint32_t> stops, bool priority, std::uint32_t round_lanes = 1U) {
        rows_.at(slot) = 0U;
        auto held = std::exchange(prefetched_[slot], std::nullopt);
        if (!adapter_.is_open(slot)) return {};
        if (room == 0U) { ++stats_.no_room; return {}; }
        if (priority) { ++stats_.priority; return {}; }
        if (!adapter_.proposing(slot)) { ++stats_.lossy; return {}; }
        const std::uint32_t cap = paged::copy_cap(std::max(round_lanes, 1U));
        const std::uint32_t asked = std::min(room, cap);
        const Lane lane{slot, pending, asked, stops};
        paged::Proposal row{};
        const auto start = Clock::now();
        if (held && held->pending == pending && held->consumed == adapter_.consumed(slot) && held->room >= asked &&
            held->cap >= cap) {
            // The cohort row: copied at a room at least as large, so its first `asked` tokens are this lane's copy.
            row = held->row;
            ++stats_.prefetch_used;
        } else if (device_live()) {
            flush();
            if (device_live()) {
                if (device_->query(std::span<const Lane>(&lane, 1U), std::span<paged::Proposal>(&row, 1U))) {
                    ++stats_.device_queries;
                    ++stats_.device_query_lanes;
                } else {
                    fault("query");
                    row = adapter_.host(slot).propose(pending, asked);
                }
            } else row = adapter_.host(slot).propose(pending, asked);
        } else row = adapter_.host(slot).propose(pending, asked);
        if (device_bound() && options_.check_oracle) check(slot, pending, asked, row);
        if (!sane(row)) row = paged::Proposal{};
        auto round = adapter_.adopt(std::span<const Lane>(&lane, 1U), std::span<const paged::Proposal>(&row, 1U));
        auto& out = round.proposals[0];
        out.count = std::min(out.count, asked);
        stats_.probe_ms += ms_since(start);
        ++stats_.probes;
        if (out.count != 0U) ++stats_.hits;
        stats_.proposed += out.count;
        rows_[slot] = out.count;
        return out;
    }

    // The verified round of the slot (adapter.finish). `verified` / `accepted`: target rows that checked a draft of
    // this cycle / drafts the target confirmed; they count only when the cycle drafted from this source.
    void finish(std::uint32_t slot, std::uint32_t pending, std::span<const std::uint32_t> emitted,
        std::uint32_t verified, std::uint32_t accepted) {
        prefetched_.at(slot).reset();
        if (!adapter_.is_open(slot)) return;
        if (emitted.empty()) {
            cancel(slot);
            return;
        }
        const std::uint32_t rows = std::exchange(rows_[slot], 0U);
        stats_.verified += std::min(rows, verified);
        const std::uint32_t kept = std::min({rows, verified, accepted});
        stats_.accepted += kept;
        adapter_.note_accepted(kept);
        const bool whole = adapter_.proposing(slot);
        const std::size_t done = adapter_.finish(slot, pending, emitted);
        stats_.committed += done;
        // A slot that dropped a token stops proposing until a rewind uploads it again: nothing to mirror.
        if (!whole || !adapter_.proposing(slot) || !device_live()) return;
        auto& queued = queue_.emplace_back();
        queued.slot = slot;
        queued.tokens.reserve(emitted.size());
        queued.tokens.push_back(pending);
        queued.tokens.insert(queued.tokens.end(), emitted.begin(), emitted.end() - 1);
    }
    void cancel(std::uint32_t slot) noexcept {
        if (slot >= rows_.size()) return;
        prefetched_[slot].reset();
        if (std::exchange(rows_[slot], 0U) != 0U) ++stats_.cancelled;
    }

    // Launch every queued device append (finish() queues; the next query, upload or this call launches). One launch
    // carries every queued slot, at most commit_stride() tokens each; a slot with more takes further launches.
    void flush() {
        if (queue_.empty()) return;
        if (!device_live()) {
            queue_.clear();
            return;
        }
        const auto start = Clock::now();
        // Per slot, its queued tokens in commit order.
        std::vector<Queued> merged;
        for (auto& entry : queue_) {
            auto at = std::find_if(merged.begin(), merged.end(), [&](const Queued& m) { return m.slot == entry.slot; });
            if (at == merged.end()) merged.push_back(std::move(entry));
            else at->tokens.insert(at->tokens.end(), entry.tokens.begin(), entry.tokens.end());
        }
        queue_.clear();
        const std::size_t stride = device_->commit_stride();
        std::vector<std::size_t> sent(merged.size(), 0U);
        for (;;) {
            std::vector<LaneTokens> lanes;
            std::vector<std::size_t> owner;
            for (std::size_t m = 0; m < merged.size() && lanes.size() < paged::kMaxLanes; ++m) {
                const std::size_t left = merged[m].tokens.size() - sent[m];
                if (left == 0U) continue;
                lanes.push_back({merged[m].slot,
                    std::span<const std::uint32_t>(merged[m].tokens).subspan(sent[m], std::min(stride, left))});
                owner.push_back(m);
            }
            if (lanes.empty()) break;
            if (!device_->commit(adapter_, lanes)) {
                fault("commit");
                return;
            }
            ++stats_.device_commits;
            for (std::size_t l = 0; l < lanes.size(); ++l) {
                sent[owner[l]] += lanes[l].tokens.size();
                stats_.device_commit_tokens += lanes[l].tokens.size();
            }
        }
        stats_.commit_ms += ms_since(start);
    }

    // One JSON object for receipts.
    [[nodiscard]] std::string receipt() const {
        const auto& s = stats_;
        const auto n = [](std::uint64_t value) { return std::to_string(value); };
        char ms[96];
        std::snprintf(ms, sizeof(ms), ",\"probe_ms\":%.6f,\"commit_ms\":%.6f", s.probe_ms, s.commit_ms);
        return "{\"identity\":\"" + std::string(identity()) + "\",\"device\":\"" +
               (device_live() ? "live" : device_bound() ? "retired" : "host") + "\",\"probes\":" + n(s.probes) +
               ",\"hits\":" + n(s.hits) + ",\"no_room\":" + n(s.no_room) + ",\"priority\":" + n(s.priority) +
               ",\"lossy\":" + n(s.lossy) + ",\"proposed\":" + n(s.proposed) + ",\"verified\":" + n(s.verified) +
               ",\"accepted\":" + n(s.accepted) + ",\"cancelled\":" + n(s.cancelled) + ",\"committed\":" +
               n(s.committed) + ",\"device_queries\":" + n(s.device_queries) + ",\"device_query_lanes\":" +
               n(s.device_query_lanes) + ",\"prefetch_rounds\":" + n(s.prefetch_rounds) + ",\"prefetch_used\":" +
               n(s.prefetch_used) + ",\"device_commits\":" + n(s.device_commits) + ",\"device_commit_tokens\":" +
               n(s.device_commit_tokens) + ",\"device_uploads\":" + n(s.device_uploads) + ",\"device_faults\":" +
               n(s.device_faults) + ",\"oracle_checks\":" + n(s.oracle_checks) + ",\"oracle_mismatches\":" +
               n(s.oracle_mismatches) + ms + "}";
    }

private:
    using Clock = std::chrono::steady_clock;
    struct Prefetched {
        std::uint32_t pending = 0, room = 0, consumed = 0, cap = 0;
        paged::Proposal row{};
    };
    struct Queued {
        std::uint32_t slot = 0;
        std::vector<std::uint32_t> tokens;
    };

    [[nodiscard]] static double ms_since(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    // A device row is used only when it is a possible answer: a count within the copy bound and ids of the vocabulary.
    [[nodiscard]] bool sane(const paged::Proposal& row) const noexcept {
        if (row.count > paged::kMaxCopy) return false;
        if (options_.vocab != 0U)
            for (std::uint32_t k = 0; k < row.count; ++k)
                if (row.tokens[k] >= options_.vocab) return false;
        return true;
    }
    void check(std::uint32_t slot, std::uint32_t pending, std::uint32_t asked, paged::Proposal& row) {
        const paged::Proposal host = adapter_.host(slot).propose(pending, asked);
        ++stats_.oracle_checks;
        const std::uint32_t count = std::min(row.count, asked);
        const bool same = row.match_length == host.match_length && count == host.count &&
            (host.match_length == 0U || row.source_end == host.source_end) &&
            (count == 0U || std::memcmp(row.tokens, host.tokens, count * sizeof(std::uint32_t)) == 0);
        if (same) return;
        if (stats_.oracle_mismatches++ == 0U)
            std::fprintf(stderr, "paged lookup: device proposal differs from the host statement (slot %u, consumed %u); "
                "the host row is used\n", slot, adapter_.consumed(slot));
        row = host;
    }
    void upload(std::uint32_t slot) {
        if (!device_live()) return;
        if (device_->upload(adapter_, slot)) ++stats_.device_uploads;
        else fault("upload");
    }
    void drop_queued(std::uint32_t slot) {
        std::erase_if(queue_, [slot](const Queued& entry) { return entry.slot == slot; });
    }
    void fault(const char* what) {
        ++stats_.device_faults;
        device_failed_ = true;
        queue_.clear();
        for (auto& row : prefetched_) row.reset();
        std::fprintf(stderr, "paged lookup: device %s failed; the host statement serves the rest of the run "
            "(emitted ids are unchanged)\n", what);
    }

    Options options_;
    PagedLookupEngineAdapter adapter_;
    std::unique_ptr<DraftDevice> device_;
    bool device_failed_ = false;
    std::vector<std::uint32_t> rows_;                    // per slot: draft rows this owner proposed for the open cycle
    std::vector<std::optional<Prefetched>> prefetched_;  // per slot: the cohort query's row for this round
    std::vector<Queued> queue_;                          // device appends not launched yet, in commit order
    DraftStats stats_;
};

}  // namespace strix::lookup::paged_engine

#pragma once
// Shared round execution scratch arena (CohortExecutionArena) and memory-decoupling accounting.
//
// Decouples transient forward/verify window scratch (~2.2 GB/slot in the legacy per-slot layout)
// from persistent per-slot state across C = 1..64 concurrent slots:
//   - CohortExecutionArena: 1 per engine, fixed size independent of C (max_verify_rows = 64,
//     default 1.35 GiB budget), holding transient workspaces (4-stream +128B-padded HC buffers,
//     GDN QKVZ/core scratch, QSA query/score/union buffers, MoE A8 codes/accumulators/CSR tables,
//     64-row logits/topk buffer, and double-buffered DeviceEpochPacket[2]).
//   - Persistent per-slot state: only GDN recurrent matrix, conv history, device n-gram/trigram ring,
//     slot page table, and optional leased drafter ring.
//
// Backend-neutral and host-testable: strict power-of-two alignment, overflow-checked byte layout,
// budget accounting, and RAII round-lease / fence gating.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace strix::session {

enum class ArenaRegion : std::uint8_t {
    hc_streams = 0,     // 4-stream +128B non-4K padded HyperConnections buffers
    gdn_scratch,        // GDN QKVZ / core recurrence transient scratch
    qsa_scratch,        // QSA query / score / block-union transient buffers
    moe_scratch,        // MoE A8 codes / accumulators / 256-expert union CSR tables
    head_logits_topk,   // up to 64-row LM-head logits and top-k scratch
    epoch_packets,      // double-buffered DeviceEpochPacket[2]
    extra,              // optional engine-declared transient round scratch
};

inline constexpr std::size_t kArenaRegions = 7U;
inline constexpr std::uint32_t kCohortMaxConcurrency = 64U;
inline constexpr std::uint32_t kCohortMaxVerifyRows = 64U;
inline constexpr std::size_t kCohortMinAlign = 128U;
inline constexpr std::size_t kCohortDefaultAlign = 256U;
inline constexpr std::size_t kHcNon4kPadBytes = 128U;
inline constexpr std::uint64_t kCohortDefaultBudgetBytes = 1449551616ULL;  // ~1.35 GiB, 256B-aligned
inline constexpr std::uint64_t kLegacyCoupledPerSlotScratchBytes = 2200ULL * 1024ULL * 1024ULL;

struct ArenaRegionSpec {
    std::uint64_t bytes = 0ULL;
    std::size_t align = 0U;  // 0 = inherit arena alignment; otherwise power-of-two >= arena alignment or clamped up
};

// Engine/model-supplied transient scratch specification (fixed for the engine, independent of C).
struct CohortArenaSpec {
    std::uint32_t max_verify_rows = kCohortMaxVerifyRows;
    std::uint32_t max_concurrency = kCohortMaxConcurrency;
    std::size_t alignment = kCohortDefaultAlign;
    std::uint64_t budget_bytes = kCohortDefaultBudgetBytes;
    std::array<ArenaRegionSpec, kArenaRegions> regions{};

    [[nodiscard]] ArenaRegionSpec& region(ArenaRegion r) {
        const auto idx = static_cast<std::size_t>(r);
        if (idx >= kArenaRegions) throw std::out_of_range("cohort arena: invalid ArenaRegion");
        return regions[idx];
    }
    [[nodiscard]] const ArenaRegionSpec& region(ArenaRegion r) const {
        const auto idx = static_cast<std::size_t>(r);
        if (idx >= kArenaRegions) throw std::out_of_range("cohort arena: invalid ArenaRegion");
        return regions[idx];
    }
};

// Model geometry for computing default transient round-scratch sizes across C = 1..64.
struct CohortModelArenaShape {
    std::uint32_t hidden = 2048U;
    std::uint32_t hc_streams = 4U;
    std::uint32_t hc_rank = 256U;
    std::uint32_t gdn_qkv_width = 6144U;
    std::uint32_t gdn_z_width = 4096U;
    std::uint32_t gdn_value_heads = 32U;
    std::uint32_t gdn_head_dim = 128U;
    std::uint32_t qsa_q_heads = 16U;
    std::uint32_t qsa_kv_heads = 2U;
    std::uint32_t qsa_head_dim = 256U;
    std::uint32_t qsa_max_active_blocks = 2048U;
    std::uint32_t moe_experts = 256U;
    std::uint32_t moe_top_k = 8U;
    std::uint32_t moe_intermediate = 512U;
    std::uint32_t vocab_size = 248320U;
    std::uint32_t max_verify_rows = kCohortMaxVerifyRows;
    std::uint32_t max_concurrency = kCohortMaxConcurrency;
    std::uint64_t epoch_packet_bytes = 512ULL;
    std::uint64_t budget_bytes = kCohortDefaultBudgetBytes;
    std::size_t alignment = kCohortDefaultAlign;
};

namespace detail {

[[nodiscard]] constexpr bool is_power_of_two(std::size_t v) noexcept { return v != 0U && std::has_single_bit(v); }

[[nodiscard]] inline std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b) {
    if (a != 0ULL && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw std::length_error("cohort arena: size multiplication overflow");
    return a * b;
}

[[nodiscard]] inline std::uint64_t checked_add_u64(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a)
        throw std::length_error("cohort arena: size addition overflow");
    return a + b;
}

[[nodiscard]] inline std::uint64_t align_up_u64(std::uint64_t value, std::size_t align) {
    if (!is_power_of_two(align)) throw std::invalid_argument("cohort arena: alignment must be a power of two");
    const std::uint64_t mask = static_cast<std::uint64_t>(align) - 1ULL;
    return checked_add_u64(value, mask) & ~mask;
}

}  // namespace detail

// Builds a CohortArenaSpec from model geometry, fixed for max_verify_rows (default 64) and independent of C.
[[nodiscard]] inline CohortArenaSpec make_cohort_arena_spec(const CohortModelArenaShape& shape) {
    if (shape.hidden == 0U || shape.hc_streams == 0U || shape.max_verify_rows == 0U ||
        shape.max_verify_rows > kCohortMaxVerifyRows || shape.max_concurrency == 0U ||
        shape.max_concurrency > kCohortMaxConcurrency || shape.vocab_size == 0U ||
        !detail::is_power_of_two(shape.alignment) || shape.alignment < kCohortMinAlign)
        throw std::invalid_argument("cohort arena: invalid model shape or alignment");

    const std::uint64_t rows = shape.max_verify_rows;
    const std::uint64_t row_hidden_bytes = detail::checked_mul_u64(shape.hidden, sizeof(std::uint16_t));
    const std::uint64_t hc_stream_stride =
        detail::checked_add_u64(detail::checked_mul_u64(shape.hc_streams, row_hidden_bytes), kHcNon4kPadBytes);
    const std::uint64_t hc_streams_bytes = detail::checked_add_u64(
        detail::checked_mul_u64(rows, detail::checked_mul_u64(hc_stream_stride, 2ULL)),
        detail::checked_mul_u64(rows, detail::checked_mul_u64(shape.hc_rank, sizeof(float))));

    const std::uint64_t gdn_width = detail::checked_add_u64(shape.gdn_qkv_width, shape.gdn_z_width);
    const std::uint64_t gdn_core =
        detail::checked_mul_u64(shape.gdn_value_heads, detail::checked_mul_u64(shape.gdn_head_dim, sizeof(float)));
    const std::uint64_t gdn_scratch_bytes = detail::checked_mul_u64(
        rows, detail::checked_add_u64(detail::checked_mul_u64(gdn_width, sizeof(float)), gdn_core));

    const std::uint64_t qsa_q_bytes = detail::checked_mul_u64(
        rows, detail::checked_mul_u64(shape.qsa_q_heads, detail::checked_mul_u64(shape.qsa_head_dim, sizeof(float))));
    const std::uint64_t qsa_scores_bytes = detail::checked_mul_u64(
        rows, detail::checked_mul_u64(shape.qsa_q_heads,
                                      detail::checked_mul_u64(shape.qsa_max_active_blocks, sizeof(float))));
    const std::uint64_t qsa_union_bytes = detail::checked_mul_u64(
        rows, detail::checked_mul_u64(shape.qsa_max_active_blocks, sizeof(std::uint32_t)));
    const std::uint64_t qsa_scratch_bytes =
        detail::checked_add_u64(qsa_q_bytes, detail::checked_add_u64(qsa_scores_bytes, qsa_union_bytes));

    std::uint64_t moe_scratch_bytes = 0ULL;
    if (shape.moe_experts != 0U && shape.moe_top_k != 0U) {
        const std::uint64_t moe_a8_codes = detail::checked_mul_u64(rows, shape.hidden);
        const std::uint64_t moe_routed_slots = detail::checked_mul_u64(rows, shape.moe_top_k);
        const std::uint64_t moe_accum = detail::checked_mul_u64(
            moe_routed_slots, detail::checked_mul_u64(shape.moe_intermediate, sizeof(float) * 2ULL));
        const std::uint64_t moe_csr = detail::checked_mul_u64(
            detail::checked_add_u64(shape.moe_experts, moe_routed_slots), sizeof(std::uint32_t) * 4ULL);
        moe_scratch_bytes =
            detail::checked_add_u64(moe_a8_codes, detail::checked_add_u64(moe_accum, moe_csr));
    }

    const std::uint64_t head_logits_bytes = detail::checked_add_u64(
        detail::checked_mul_u64(rows, detail::checked_mul_u64(shape.vocab_size, sizeof(float))),
        detail::checked_mul_u64(rows, 1024ULL * sizeof(float)));

    const std::uint64_t epoch_bytes = detail::checked_mul_u64(2ULL, shape.epoch_packet_bytes);

    CohortArenaSpec spec;
    spec.max_verify_rows = shape.max_verify_rows;
    spec.max_concurrency = shape.max_concurrency;
    spec.alignment = shape.alignment;
    spec.budget_bytes = shape.budget_bytes;
    spec.region(ArenaRegion::hc_streams) = {hc_streams_bytes, shape.alignment};
    spec.region(ArenaRegion::gdn_scratch) = {gdn_scratch_bytes, shape.alignment};
    spec.region(ArenaRegion::qsa_scratch) = {qsa_scratch_bytes, shape.alignment};
    spec.region(ArenaRegion::moe_scratch) = {moe_scratch_bytes, shape.alignment};
    spec.region(ArenaRegion::head_logits_topk) = {head_logits_bytes, shape.alignment};
    spec.region(ArenaRegion::epoch_packets) = {epoch_bytes, 128U};
    return spec;
}

struct ArenaRegionSlice {
    std::uint64_t offset = 0ULL;
    std::uint64_t size = 0ULL;
    std::uint64_t aligned_size = 0ULL;
    std::size_t align = 0U;
    bool present = false;
};

// Deterministic byte-offset layout of the shared CohortExecutionArena.
class CohortExecutionArenaLayout {
public:
    CohortExecutionArenaLayout() = default;

    explicit CohortExecutionArenaLayout(const CohortArenaSpec& spec)
        : max_verify_rows_(spec.max_verify_rows),
          max_concurrency_(spec.max_concurrency),
          alignment_(spec.alignment),
          budget_bytes_(spec.budget_bytes) {
        if (max_verify_rows_ == 0U || max_verify_rows_ > kCohortMaxVerifyRows)
            throw std::invalid_argument("cohort arena layout: max_verify_rows must be in 1..64");
        if (max_concurrency_ == 0U || max_concurrency_ > kCohortMaxConcurrency)
            throw std::invalid_argument("cohort arena layout: max_concurrency must be in 1..64");
        if (!detail::is_power_of_two(alignment_) || alignment_ < kCohortMinAlign)
            throw std::invalid_argument("cohort arena layout: alignment must be power-of-two >= 128");

        std::uint64_t cursor = 0ULL;
        for (std::size_t i = 0; i < kArenaRegions; ++i) {
            const auto& req = spec.regions[i];
            const std::size_t reg_align = req.align == 0U ? alignment_ : req.align;
            if (!detail::is_power_of_two(reg_align) || reg_align < kCohortMinAlign)
                throw std::invalid_argument("cohort arena layout: region alignment must be power-of-two >= 128");
            const std::size_t effective_align = std::max(alignment_, reg_align);
            if (req.bytes == 0ULL) {
                slices_[i] = {0ULL, 0ULL, 0ULL, effective_align, false};
                continue;
            }
            const std::uint64_t start = detail::align_up_u64(cursor, effective_align);
            const std::uint64_t span = detail::align_up_u64(req.bytes, effective_align);
            cursor = detail::checked_add_u64(start, span);
            slices_[i] = {start, req.bytes, span, effective_align, true};
            used_bytes_ = detail::checked_add_u64(used_bytes_, req.bytes);
        }
        total_bytes_ = cursor == 0ULL ? 0ULL : detail::align_up_u64(cursor, alignment_);
        if (budget_bytes_ != 0ULL && total_bytes_ > budget_bytes_)
            throw std::invalid_argument("cohort arena layout: total_bytes exceeds budget_bytes");
    }

    [[nodiscard]] std::uint32_t max_verify_rows() const noexcept { return max_verify_rows_; }
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept { return max_concurrency_; }
    [[nodiscard]] std::size_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] std::uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    [[nodiscard]] std::uint64_t used_bytes() const noexcept { return used_bytes_; }
    [[nodiscard]] std::uint64_t total_bytes() const noexcept { return total_bytes_; }
    [[nodiscard]] std::uint64_t alignment_overhead_bytes() const noexcept { return total_bytes_ - used_bytes_; }
    [[nodiscard]] std::uint64_t remaining_budget_bytes() const noexcept {
        return budget_bytes_ > total_bytes_ ? budget_bytes_ - total_bytes_ : 0ULL;
    }
    [[nodiscard]] bool fits_budget() const noexcept {
        return budget_bytes_ == 0ULL || total_bytes_ <= budget_bytes_;
    }

    [[nodiscard]] bool present(ArenaRegion r) const noexcept { return slice(r).present; }
    [[nodiscard]] std::uint64_t offset(ArenaRegion r) const {
        const auto& s = slice(r);
        if (!s.present) throw std::logic_error("cohort arena layout: requested region is absent");
        return s.offset;
    }
    [[nodiscard]] std::uint64_t size(ArenaRegion r) const noexcept { return slice(r).size; }
    [[nodiscard]] std::size_t region_alignment(ArenaRegion r) const noexcept { return slice(r).align; }
    [[nodiscard]] const ArenaRegionSlice& slice(ArenaRegion r) const {
        const auto idx = static_cast<std::size_t>(r);
        if (idx >= kArenaRegions) throw std::out_of_range("cohort arena layout: invalid ArenaRegion");
        return slices_[idx];
    }

private:
    std::uint32_t max_verify_rows_ = 0U;
    std::uint32_t max_concurrency_ = 0U;
    std::size_t alignment_ = kCohortDefaultAlign;
    std::uint64_t budget_bytes_ = 0ULL;
    std::uint64_t used_bytes_ = 0ULL;
    std::uint64_t total_bytes_ = 0ULL;
    std::array<ArenaRegionSlice, kArenaRegions> slices_{};
};

// Persistent per-slot state breakdown (decoupled from CohortExecutionArena).
struct PersistentSlotStateSpec {
    std::uint64_t recurrent_state_bytes = 0ULL;     // e.g., GDN recurrent matrix (BF16 or FP32)
    std::uint64_t conv_history_bytes = 0ULL;        // GDN / PLE 4-tap convolution history
    std::uint64_t history_ring_bytes = 0ULL;        // device n-gram / trigram lookup ring
    std::uint64_t page_table_bytes = 0ULL;          // paged KV page table array
    std::uint64_t drafter_ring_bytes = 0ULL;        // optional leased block-drafter context ring

    [[nodiscard]] std::uint64_t total_bytes() const {
        return detail::checked_add_u64(
            recurrent_state_bytes,
            detail::checked_add_u64(
                conv_history_bytes,
                detail::checked_add_u64(history_ring_bytes,
                                        detail::checked_add_u64(page_table_bytes, drafter_ring_bytes))));
    }
};

// Explicit budget accounting verifying decoupling of shared round scratch from persistent per-slot state.
struct CohortMemoryBudget {
    std::uint64_t shared_arena_bytes = 0ULL;
    std::uint64_t persistent_per_slot_bytes = 0ULL;
    std::uint64_t provisional_bank_bytes = 0ULL;

    [[nodiscard]] std::uint64_t total_bytes(std::uint32_t total_slots, std::uint32_t active_lanes) const {
        const auto slot_bytes = detail::checked_mul_u64(total_slots, persistent_per_slot_bytes);
        const auto bank_bytes = detail::checked_mul_u64(active_lanes, provisional_bank_bytes);
        return detail::checked_add_u64(shared_arena_bytes, detail::checked_add_u64(slot_bytes, bank_bytes));
    }

    [[nodiscard]] std::uint64_t legacy_coupled_bytes(
        std::uint32_t total_slots,
        std::uint64_t legacy_per_slot_scratch_bytes = kLegacyCoupledPerSlotScratchBytes) const {
        const auto per_slot = detail::checked_add_u64(persistent_per_slot_bytes, legacy_per_slot_scratch_bytes);
        return detail::checked_mul_u64(total_slots, per_slot);
    }

    [[nodiscard]] std::uint64_t saved_bytes(
        std::uint32_t total_slots, std::uint32_t active_lanes,
        std::uint64_t legacy_per_slot_scratch_bytes = kLegacyCoupledPerSlotScratchBytes) const {
        const auto legacy = legacy_coupled_bytes(total_slots, legacy_per_slot_scratch_bytes);
        const auto decoupled = total_bytes(total_slots, active_lanes);
        return legacy > decoupled ? legacy - decoupled : 0ULL;
    }
};

// Engine-owned single shared round execution scratch arena (C = 1..64, max_verify_rows = 64).
// The caller supplies the backing device/host base address (or nullptr for pure layout/accounting tests)
// aligned to layout.alignment(), plus a completion fence proving all GPU accesses completed before reuse.
class CohortExecutionArena {
public:
    using Fence = std::function<bool()>;

    CohortExecutionArena(CohortExecutionArenaLayout layout, std::uintptr_t base_address, Fence fence)
        : layout_(std::move(layout)), base_address_(base_address), fence_(std::move(fence)) {
        if (!fence_) throw std::invalid_argument("cohort arena: completion fence is required");
        if (base_address_ != 0U && (base_address_ % layout_.alignment()) != 0U)
            throw std::invalid_argument("cohort arena: base address violates arena alignment");
    }

    CohortExecutionArena(const CohortExecutionArena&) = delete;
    CohortExecutionArena& operator=(const CohortExecutionArena&) = delete;

    class RoundLease {
    public:
        RoundLease(RoundLease&& other) noexcept
            : arena_(std::exchange(other.arena_, nullptr)),
              round_id_(other.round_id_),
              rows_(other.rows_),
              lanes_(other.lanes_) {}

        RoundLease& operator=(RoundLease&&) = delete;

        ~RoundLease() {
            if (arena_) arena_->phase_ = Phase::fenced;
        }

        void complete() noexcept {
            if (auto* a = std::exchange(arena_, nullptr)) a->phase_ = Phase::idle;
        }

        [[nodiscard]] std::uint64_t round_id() const noexcept { return round_id_; }
        [[nodiscard]] std::uint32_t active_rows() const noexcept { return rows_; }
        [[nodiscard]] std::uint32_t active_lanes() const noexcept { return lanes_; }

        [[nodiscard]] std::uintptr_t region_address(ArenaRegion region) const {
            if (!arena_) throw std::logic_error("cohort arena lease: expired lease");
            const std::uint64_t off = arena_->layout_.offset(region);
            if (off > std::numeric_limits<std::uintptr_t>::max() - arena_->base_address_)
                throw std::length_error("cohort arena lease: region address overflow");
            return arena_->base_address_ + static_cast<std::uintptr_t>(off);
        }

        template <class T = void>
        [[nodiscard]] T* region_ptr(ArenaRegion region) const {
            return reinterpret_cast<T*>(region_address(region));
        }

    private:
        friend class CohortExecutionArena;
        RoundLease(CohortExecutionArena& arena, std::uint64_t round_id, std::uint32_t rows, std::uint32_t lanes) noexcept
            : arena_(&arena), round_id_(round_id), rows_(rows), lanes_(lanes) {}

        CohortExecutionArena* arena_;
        std::uint64_t round_id_;
        std::uint32_t rows_;
        std::uint32_t lanes_;
    };

    [[nodiscard]] std::optional<RoundLease> try_acquire(std::uint32_t round_rows, std::uint32_t active_lanes) {
        if (round_rows == 0U || round_rows > layout_.max_verify_rows() || active_lanes == 0U ||
            active_lanes > layout_.max_concurrency() || !available())
            return std::nullopt;
        phase_ = Phase::borrowed;
        ++rounds_executed_;
        peak_round_rows_ = std::max(peak_round_rows_, round_rows);
        peak_active_lanes_ = std::max(peak_active_lanes_, active_lanes);
        return RoundLease(*this, rounds_executed_, round_rows, active_lanes);
    }

    [[nodiscard]] bool available() {
        if (phase_ == Phase::fenced && fence_()) phase_ = Phase::idle;
        return phase_ == Phase::idle;
    }

    [[nodiscard]] const CohortExecutionArenaLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] std::uintptr_t base_address() const noexcept { return base_address_; }
    [[nodiscard]] std::uint64_t rounds_executed() const noexcept { return rounds_executed_; }
    [[nodiscard]] std::uint32_t peak_round_rows() const noexcept { return peak_round_rows_; }
    [[nodiscard]] std::uint32_t peak_active_lanes() const noexcept { return peak_active_lanes_; }

private:
    enum class Phase : std::uint8_t { idle, borrowed, fenced };

    CohortExecutionArenaLayout layout_;
    std::uintptr_t base_address_ = 0U;
    Fence fence_;
    Phase phase_ = Phase::idle;
    std::uint64_t rounds_executed_ = 0ULL;
    std::uint32_t peak_round_rows_ = 0U;
    std::uint32_t peak_active_lanes_ = 0U;
};

}  // namespace strix::session

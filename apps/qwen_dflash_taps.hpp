#pragma once
// Which target rows of a Qwen request reach the block drafter's tap plane (--dflash, qwen_dflash_binding.hpp): the
// serial step that carries each tap row and, for the rows a known-row owner computes (a verify window, a tiled prompt
// block), which of them a draft can ever read. No device call lives here: a row is handed to the caller's store,
// which copies it into the plane. Host only, so the selection has a host regression test.
//
// Model-specific content: the two serial steps (the expanded-hidden write of mlp_inject; the hidden write of the next
// layer's attn_hyper_mix for the block-input row).
#include "strix/execution_runtime.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/target_tap.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::qwen_dflash {

// The serial step that carries a tap row, by the drafter's tap point: the MLP injection of a tapped layer (its one
// write is the layer's post-mix residual [streams][hidden]), or for block_input the attention input mix of the layer
// after a tapped one (its first write is that layer's collapsed block input [hidden]).
class TapSite {
public:
    // tapped(layer): the drafter reads a tap of the target layer.
    TapSite(spec::TargetTapPoint point, std::function<bool(std::uint32_t)> tapped, std::uint64_t hidden,
            std::uint64_t streams)
        : point_(point), tapped_(std::move(tapped)), block_input_(point == spec::TargetTapPoint::block_input),
          row_elements_(block_input_ ? hidden : hidden * streams) {
        if (!tapped_ || row_elements_ == 0U) throw std::invalid_argument("--dflash: the tap site has no row");
    }

    // The capture layer whose tap row this step writes (nullopt: the step carries no tap).
    template <class Layer>
    [[nodiscard]] std::optional<std::uint32_t> capture_layer(SerialOp op, const Layer& layer) const {
        if (!layer) return std::nullopt;
        const auto at = static_cast<std::uint32_t>(*layer);
        if (!block_input_) return op == SerialOp::mlp_inject && tapped_(at) ? std::optional(at) : std::nullopt;
        return op == SerialOp::attn_hyper_mix && at != 0U && tapped_(at - 1U) ? std::optional(at - 1U) : std::nullopt;
    }
    [[nodiscard]] std::optional<std::uint32_t> capture_layer(const ExecutionDispatchContext& c) const {
        return capture_layer(c.op, c.layer);
    }
    // The step's writes have the tapped form: one row, the tap row first.
    [[nodiscard]] bool writes_tap_row(const ExecutionDispatchContext& c) const {
        const auto buffer = block_input_ ? ExecutionBufferClass::hidden : ExecutionBufferClass::expanded_hidden;
        return c.logical_rows == 1U && c.writes.size() == (block_input_ ? 2U : 1U) &&
               c.writes.front().buffer.buffer_class == buffer;
    }
    // Bytes per element of the resolved tap row (0: neither BF16 nor FP32 rows of this width).
    [[nodiscard]] unsigned element_bytes(std::uint64_t row_bytes) const noexcept {
        const auto element = row_bytes / row_elements_;
        return row_bytes % row_elements_ == 0U && (element == 2U || element == 4U) ? static_cast<unsigned>(element) : 0U;
    }
    [[nodiscard]] const char* name() const noexcept { return spec::target_tap_point_name(point_); }
    [[nodiscard]] bool block_input() const noexcept { return block_input_; }

    // The steps of a serial plan (a range of steps with .op and .layer) that carry a tap row, ascending.
    template <class Steps>
    [[nodiscard]] std::vector<std::size_t> steps(const Steps& all) const {
        std::vector<std::size_t> out;
        std::size_t index = 0U;
        for (const auto& step : all) {
            if (capture_layer(step.op, step.layer)) out.push_back(index);
            ++index;
        }
        return out;
    }

private:
    spec::TargetTapPoint point_;
    std::function<bool(std::uint32_t)> tapped_;
    bool block_input_;
    std::uint64_t row_elements_;
};

// The taps of rows a known-row owner computes (a verify window, a tiled prompt block), shared by both arms. A row
// context that does not have the tapped form is never thrown into the target's execution: the taps stop, the plane
// then misses committed positions, and the drafter waits (its rounds or cycles are the target's own) until the held
// rows cover its context again.
//
// Store: const char* store(std::uint32_t capture_layer, const ExecutionDispatchContext& row), which copies the
// row's first write into the plane; nullptr on success, otherwise the reason the taps stop. It must not throw.
template <class Store>
class RowTaps {
public:
    using RowContext = std::function<ExecutionDispatchContext(std::uint32_t)>;

    // capacity: positions of the plane. keep: plane rows before an anchor a draft reads (0: every row).
    RowTaps(const TapSite& site, Store store, std::uint64_t capacity, std::uint64_t keep)
        : site_(site), store_(std::move(store)), capacity_(capacity), keep_(keep) {}

    // A prompt of known length: rows below its last `keep` rows (other than the sequence start) are never read by a
    // draft of the request.
    void set_floor(std::uint64_t prompt_rows) noexcept {
        floor_ = keep_ != 0U && prompt_rows > keep_ ? prompt_rows - keep_ : 0U;
    }

    // One computed row of a tapped step.
    void tap(const ExecutionDispatchContext& c) noexcept {
        if (!broken_.empty()) return;
        try {
            const auto layer = site_.capture_layer(c);
            if (!layer) return;
            if (c.position >= capacity_) return;                  // past the context: never committed
            if (c.position < floor_ && c.position != 0U) return;  // below every context this request drafts from
            if (!site_.writes_tap_row(c)) return stop("a tap-carrying step does not write one row of the tapped form");
            if (const char* reason = store_(*layer, c)) return stop(reason);
            ++rows_;
        } catch (const std::exception&) {
            stop("a tap copy failed");
        }
    }
    // Every row of a verify window's tapped step.
    void window(const RowContext& row, std::uint32_t rows) noexcept {
        for (std::uint32_t r = 0U; r < rows; ++r)
            if (!tap_row(row, r)) return;
    }
    // A tiled prompt block's tapped step: the rows a later anchor's context can reach (the block's last `keep` rows,
    // and row 0 of a block that starts the sequence, first: it restarts the plane).
    void block(const RowContext& row, std::uint32_t rows) noexcept {
        if (!broken_.empty() || rows == 0U) return;
        ExecutionDispatchContext first;
        if (!context(row, 0U, first) || !tapped(first)) return;
        const auto plan = spec::dflash::prefill_tap_rows(first.position, rows, keep_);
        if (plan.first == 0U || plan.sequence_start) tap(first);
        for (std::uint32_t r = std::max(plan.first, 1U); r < rows; ++r)
            if (!tap_row(row, r)) return;
    }

    // Empty: every row had the tapped form.
    [[nodiscard]] const std::string& stopped() const noexcept { return broken_; }
    // Rows stored so far (one per tapped layer and position).
    [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }

private:
    [[nodiscard]] bool tapped(const ExecutionDispatchContext& c) const noexcept {
        try {
            return site_.capture_layer(c).has_value();
        } catch (const std::exception&) {
            return false;
        }
    }
    void stop(const char* reason) noexcept {
        try {
            if (broken_.empty()) broken_ = reason;
        } catch (const std::exception&) {
        }
    }
    // False: the row has no context (past the rows of this session: a cohort member) or the context is unreadable.
    [[nodiscard]] bool context(const RowContext& row, std::uint32_t r, ExecutionDispatchContext& out) noexcept {
        try {
            out = row(r);
            return true;
        } catch (const std::invalid_argument&) {
            return false;
        } catch (const std::exception&) {
            stop("a window row context is unreadable");
            return false;
        }
    }
    // False: the step has no further tapped row.
    [[nodiscard]] bool tap_row(const RowContext& row, std::uint32_t r) noexcept {
        if (!broken_.empty()) return false;
        ExecutionDispatchContext c;
        if (!context(row, r, c) || !tapped(c)) return false;  // one step per call: an untapped step has no tapped row
        tap(c);
        return true;
    }

    const TapSite& site_;
    Store store_;
    std::uint64_t capacity_;
    std::uint64_t keep_;
    std::uint64_t floor_ = 0U;
    std::uint64_t rows_ = 0U;
    std::string broken_;
};

}  // namespace strix::qwen_dflash

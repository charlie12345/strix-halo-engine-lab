#pragma once
// Two-rank exact row-split join on HIP: each rank produced `per_row` values of every one of `rows` rows (its half of an
// output split by columns: heads, groups, output rows of a projection, slots); the swap (tp_join_exec::swap over the
// shared gather callback) leaves the rank-major halves [2][rows][per_row] in one wire buffer, and the join hands back the
// one-rank layout [rows][2 * per_row] (rank 0's columns first). One row: the wire buffer already is that layout (no
// copy). More rows: one strided device copy per rank into `spread`. Values are moved, never combined: bit-exact.
// Wire buffers: pair::WireRing (two [2][slot] buffers used alternately). The producer writes this rank's half at
// mine(per_row * rows) of the CURRENT buffer (begin() picks it), then join() swaps.
// Home: shared (backend core, HIP). Bound by: ERNIE pair tensor-parallel decode (src/ernie/hip/tp_share.hpp).
#include "strix/pair/gather_fn.hpp"
#include "xport/tp_join_exec_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::xport::tp_rows_join {

class RowsJoin {
public:
    RowsJoin() = default;
    RowsJoin(unsigned rank, pair::GatherFn gather, float* wire, std::size_t slot_floats) : rank_(rank), gather_(gather) {
        if (rank > 1U) throw std::invalid_argument("tp rows join: two ranks");
        ring_.bind(wire, slot_floats);
    }
    [[nodiscard]] bool on() const noexcept { return gather_.fn != nullptr; }
    [[nodiscard]] unsigned rank() const noexcept { return rank_; }
    [[nodiscard]] std::uint64_t calls() const noexcept { return calls_; }
    // Starts a join of `count` floats per rank: returns where this rank writes its half (rank-major, contiguous).
    float* begin(std::size_t count) {
        buffer_ = ring_.next(count);
        count_ = count;
        return buffer_ + std::size_t{rank_} * count;
    }
    // Swaps the halves; returns the one-rank layout [rows][2 * per_row] (rows * per_row == the begin() count).
    const float* join(unsigned rows, std::size_t per_row, float* spread, hipStream_t s) {
        if (std::size_t{rows} * per_row != count_) throw std::logic_error("tp rows join: rows x per_row is not the begun count");
        tp_join_exec::swap(gather_, s, buffer_, count_ * sizeof(float), count_ * sizeof(float), calls_);
        if (rows == 1U) return buffer_;
        const std::size_t pitch = per_row * sizeof(float);
        for (unsigned k = 0; k < 2U; ++k)
            if (hipMemcpy2DAsync(spread + std::size_t{k} * per_row, 2U * pitch, buffer_ + std::size_t{k} * count_, pitch, pitch,
                                 rows, hipMemcpyDeviceToDevice, s) != hipSuccess)
                throw std::runtime_error("tp rows join: spread copy");
        return spread;
    }
    // join() into `dst` always (one row: one device copy of the wire buffer).
    void join_into(unsigned rows, std::size_t per_row, float* dst, hipStream_t s) {
        const float* at = join(rows, per_row, dst, s);
        if (at != dst && hipMemcpyAsync(dst, at, 2U * count_ * sizeof(float), hipMemcpyDeviceToDevice, s) != hipSuccess)
            throw std::runtime_error("tp rows join: copy");
    }
    // Swap only: the rank-major halves [2][count] (callers that select per element, e.g. slot rows by owner).
    const float* swap(hipStream_t s) {
        tp_join_exec::swap(gather_, s, buffer_, count_ * sizeof(float), count_ * sizeof(float), calls_);
        return buffer_;
    }

private:
    unsigned rank_ = 0;
    pair::GatherFn gather_{};
    pair::WireRing<float> ring_{};
    float* buffer_ = nullptr;
    std::size_t count_ = 0;
    std::uint64_t calls_ = 0;
};

}  // namespace strix::xport::tp_rows_join

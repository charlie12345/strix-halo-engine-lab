#pragma once
// Device half of the model-family rot-lut binding (strix/weight/rot_lut_family.hpp): the matrices of the stage classes
// an engine consumes, resident on the current device through the shared launcher (strix/hip_rot_lut_launcher.hpp),
// and the two launches a stage needs.
//
//   DevicePack::upload(binding)   uploads every matrix of a consumed stage class (Binding::consumes). A stage class the
//                                 engine declined stays in the pack mapping and costs no device memory.
//   view(tensor)                  the launch view of one matrix; expert(bank, e, rows) one expert, whether the bank
//                                 was packed whole (a row window of one upload) or as BANK#EXPERT entries.
//   project_rows                  decode: pack_a8 of 1 .. 64 FP32 input rows, then the integer evaluation (rows_valu up
//                                 to 4 rows, tile_iu8 beyond: the same bits either way).
//   project_prefill               prefill: pack_f16, then the FP16 tensor evaluation (its own numerical identity).
//
// Opt-in and default off: nothing here runs unless STRIX_ROT_LUT_PACK names a pack the family binding admitted. The
// launches return the HIP status of the launcher (hipErrorNotSupported, and no launch, for a tensor schedule on a
// device without the tensor instructions). No kernel lives here.
// Home: shared (HIP backend launch).
#include "strix/hip_rot_lut_launcher.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::hip_rot_lut::family {

namespace host = strix::weight::rot_lut::family;

struct DeviceEntry {
    std::string tensor, bank;
    host::Stage stage = host::Stage::head;
    bool expert_entry = false;
    std::uint32_t expert = 0;
    DeviceMatrix matrix;
};

class DevicePack {
public:
    DevicePack() = default;

    // Throws what DeviceMatrix::upload throws (std::runtime_error on a HIP failure). An empty pack for a binding that
    // is off or consumes nothing.
    [[nodiscard]] static DevicePack upload(const host::Binding& binding) {
        DevicePack out;
        if (!binding.enabled()) return out;
        out.tag_ = binding.summary.tag;
        for (const auto& bound : binding.matrices) {
            if (!binding.consumes(bound.stage)) continue;
            DeviceEntry entry;
            entry.tensor = bound.matrix.tensor;
            entry.bank = bound.bank;
            entry.stage = bound.stage;
            entry.expert_entry = bound.expert.has_value();
            entry.expert = bound.expert.value_or(0U);
            entry.matrix = DeviceMatrix::upload(bound.matrix);
            out.bytes_ += entry.matrix.device_bytes();
            out.entries_.push_back(std::move(entry));
        }
        return out;
    }

    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] const std::string& tag() const noexcept { return tag_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return bytes_; }
    [[nodiscard]] const std::vector<DeviceEntry>& entries() const noexcept { return entries_; }

    // The launch view of a matrix by its pack entry name; an empty view (rows == 0) when it is not resident.
    [[nodiscard]] MatrixView view(std::string_view tensor) const noexcept {
        for (const auto& entry : entries_)
            if (entry.tensor == tensor) return entry.matrix.view();
        return {};
    }
    // Expert `expert` of `bank` with `expert_rows` outputs: its own entry (BANK#EXPERT), else a row window of the bank.
    [[nodiscard]] MatrixView expert(std::string_view bank, std::uint32_t expert, std::uint32_t expert_rows) const noexcept {
        for (const auto& entry : entries_)
            if (entry.bank == bank && entry.expert_entry && entry.expert == expert)
                return entry.matrix.view().rows == expert_rows ? entry.matrix.view() : MatrixView{};
        return view(bank).expert(expert, expert_rows);
    }

private:
    std::vector<DeviceEntry> entries_;
    std::string tag_;
    std::uint64_t bytes_ = 0;
};

// Scratch a decode projection of `rows` input rows of `width` values needs (device memory of the caller).
struct DecodeScratch {
    std::uint32_t* codes = nullptr;  // a8_code_words(rows, width)
    float* scales = nullptr;         // a8_scales(rows, width)
};

// out[input * matrix.rows + output] = the integer evaluation of `rows` FP32 input rows (source basis, width ==
// matrix.columns). hipErrorInvalidValue for a view, a row count or a pointer outside the contract.
[[nodiscard]] inline hipError_t project_rows(const MatrixView& matrix, const float* input, unsigned rows,
    const DecodeScratch& scratch, float* out, hipStream_t stream) {
    if (matrix.rows == 0U || rows == 0U || rows > kMaxRowsInteger || input == nullptr || out == nullptr ||
        scratch.codes == nullptr || scratch.scales == nullptr)
        return hipErrorInvalidValue;
    if (const auto status = pack_a8(input, rows, matrix.columns, scratch.codes, scratch.scales, stream);
        status != hipSuccess)
        return status;
    return integer(matrix, scratch.codes, scratch.scales, rows, out, stream);
}

// The FP16 evaluation of `rows` FP32 input rows; `packed` holds rows x matrix.columns FP16 bit patterns.
[[nodiscard]] inline hipError_t project_prefill(const MatrixView& matrix, const float* input, unsigned rows,
    std::uint16_t* packed, float* out, hipStream_t stream) {
    if (matrix.rows == 0U || rows == 0U || input == nullptr || out == nullptr || packed == nullptr)
        return hipErrorInvalidValue;
    if (const auto status = pack_f16(input, rows, matrix.columns, packed, stream); status != hipSuccess) return status;
    return tile_f16(matrix, packed, rows, out, stream);
}

}  // namespace strix::hip_rot_lut::family

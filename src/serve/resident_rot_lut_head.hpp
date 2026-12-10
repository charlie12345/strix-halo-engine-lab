#pragma once
// A rot-lut family pack (strix/weight/rot_lut_family.hpp, STRIX_ROT_LUT_PACK) on the vocabulary head of a resident
// decoder (serve/resident_decoder.hpp): the head matrix of a binding that consumes the head class is uploaded through
// the shared device half (strix/hip_rot_lut_family.hpp) and bound as the decoder's head overlay, so the command line
// and the server (one decoder template) evaluate the same matrix on the same launches:
//
//   pack_a8 of the decoder's FP32 final rows, then the integer evaluation (rows_valu up to 4 rows, tile_iu8 beyond:
//   one numerical identity), then the decoder's own epilogue (the BF16 boundary and the softcap of its incumbent head).
//
// Every head projection of the decoder takes it: prompt and decode rows, verify windows, cohort lanes and the raw
// rows a block drafter scores. The decoder releases its screened plane and its low-bit rescore (both read the stored
// head), so a pick is the arg-max of the pack's full scores. No kernel lives here, and nothing of one model: the
// family supplies the checkpoint name of its head tensor. HIP only.
// Home: shared (HIP backend binding of the resident decoder).
#include "strix/hip_rot_lut_family.hpp"

#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

// Input rows of one integer launch of the head (a wider head call is cut in pieces of this many rows; a row's bits
// do not depend on the piece).
inline constexpr unsigned kRotLutHeadStageRows = 64U;

// True when the head was bound. False, and nothing uploaded, when the binding is off or does not consume the head
// class. Throws std::invalid_argument when the pack's head is not the decoder's (shape), and what the upload throws.
template <class Decoder>
bool bind_resident_rot_lut_head(Decoder& decoder, const weight::rot_lut::family::Binding& binding,
                                std::string_view head_tensor, std::ostream& log) {
    namespace host = weight::rot_lut::family;
    namespace device = hip_rot_lut::family;
    using Model = typename Decoder::ModelBinding;
    if (!binding.consumes(host::Stage::head)) return false;
    if (binding.find(head_tensor) == nullptr)
        throw std::invalid_argument(std::string(host::kPackEnv) + " (" + binding.summary.tag + "): the head class holds no " +
                                    std::string(head_tensor));
    struct State {
        device::DevicePack pack;
        hip_rot_lut::MatrixView head{};
        device::RowsStage stage;
    };
    auto state = std::make_shared<State>();
    state->pack = device::DevicePack::upload(binding);
    state->head = state->pack.view(head_tensor);
    // The decoder projects up to its row pitch per input row (pad outputs are stored vocabulary rows).
    if (state->head.columns != Model::hidden_width || state->head.rows < Decoder::kLogitPitch ||
        state->head.rows < Model::output_vocabulary)
        throw std::invalid_argument(std::string(host::kPackEnv) + " (" + binding.summary.tag + "): " +
                                    std::string(head_tensor) + " is not this decoder's [vocabulary][hidden] head");
    state->stage = device::RowsStage(Model::hidden_width, kRotLutHeadStageRows);
    const auto rows = state->head.rows, columns = state->head.columns;
    const auto bits = state->head.bits;
    const auto bytes = state->pack.device_bytes() + state->stage.device_bytes();
    decoder.bind_head_overlay({[state](const float* input, unsigned input_rows, unsigned outputs, float* out,
                                       hipStream_t stream) {
                                   const auto view = state->head.window(0U, outputs);
                                   return view.rows == 0U ? hipErrorInvalidValue
                                                          : state->stage.project(view, input, input_rows, out, stream);
                               },
                               binding.summary.tag});
    log << "strix-rot-lut-head/v1 model=" << Model::model_id << " identity=" << binding.summary.tag << " tensor="
        << head_tensor << " rows=" << rows << " columns=" << columns << " bits=" << bits << " device_bytes=" << bytes
        << " stage_rows=" << kRotLutHeadStageRows << " evaluation=a8-integer screened_head=released\n";
    return true;
}

}  // namespace strix::serve

#pragma once

#include "inkling2_mini_attention_prepare.hpp"
#include "inkling2_mini_checkpoint.hpp"
#include "strix/lowprec/row_weight.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace strix::inkling2 {

struct MiniRowWeightTensor {
    std::string name;
    lowprec::Operand operand;
    std::size_t rows;
    std::size_t columns;
};

// Target manifest. Relative projections, taps, sink, the output gate, and
// the target embedding keep their source image. Both visits use one image
// for each physical attention layer.
inline std::vector<MiniRowWeightTensor> mini_row_weight_tensors(bool head, bool attention) {
    std::vector<MiniRowWeightTensor> result;
    if (head)
        result.push_back({"unembed.weight", lowprec::int8_row_weight, kOutputVocabulary, kHiddenWidth});
    if (!attention) return result;
    constexpr std::array roles{MiniAttentionProjection::query, MiniAttentionProjection::key,
        MiniAttentionProjection::value, MiniAttentionProjection::output};
    for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer) + ".";
        for (const auto role : roles) {
            const auto spec = mini_attention_projection_spec(role);
            result.push_back({prefix + std::string(spec.tensor_suffix), lowprec::e4m3_row_weight,
                              spec.output_width, spec.input_width});
        }
    }
    return result;
}

// Returns the live source row prefix for the head and the complete source
// matrix for attention. The owner publishes the new view only after staging
// succeeds and accounts for both images while the reference remains live.
inline weight::Status mini_row_weight_source(const MiniTextWeights& checkpoint, const MiniRowWeightTensor& tensor,
                                              weight::Slice& source) {
    const auto* raw = checkpoint.find(std::string(kMiniTextTensorPrefix) + tensor.name);
    if (!raw || raw->wire_dtype != "BF16" || raw->shape.rank != 2U ||
        raw->shape.dims[0] < tensor.rows || raw->shape.dims[1] != tensor.columns)
        return {weight::Error::unsupported_shape, "invalid target row-weight source"};
    const auto storage = lowprec::row_weight_storage(tensor.operand, tensor.rows, tensor.columns);
    if (storage.bytes() == 0U || storage.codes > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t))
        return {weight::Error::unsupported_shape, "target row-weight source extent overflow"};
    return weight::subslice(raw->payload, {0U, storage.codes * sizeof(std::uint16_t)}, source);
}

} // namespace strix::inkling2

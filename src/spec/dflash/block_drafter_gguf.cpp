#include "strix/spec/dflash/block_drafter_contract.hpp"

#include "strix/weight/admission.hpp"
#include "strix/weight/tensor_access.hpp"

#include <memory>
#include <stdexcept>

namespace strix::spec::dflash {

BlockDrafterFile inspect_block_drafter_gguf(const std::filesystem::path& path, const BlockDrafterContract& contract) {
    std::shared_ptr<const weight::Source> source;
    if (const auto status = weight::open_source(path.string(), source); !status)
        throw std::runtime_error("block drafter " + path.string() + ": " + status.detail);
    weight::TensorIndex index;
    if (const auto status = weight::index_gguf(std::move(source), index); !status)
        throw std::runtime_error("block drafter " + path.string() + ": " + status.detail);
    const auto* text = weight::tensor_metadata(index, embedded_config_key);
    if (text == nullptr || text->empty())
        throw std::runtime_error("block drafter " + path.string() + ": no " + std::string(embedded_config_key) +
                                 " metadata (the drafter's config.json text)");
    BlockDrafterFile out;
    out.config = Config::from_json_text(*text);
    std::vector<BlockDrafterTensor> tensors;
    tensors.reserve(index.tensors.size());
    for (const auto& tensor : index.tensors)
        tensors.push_back({tensor.name, tensor.wire_type, tensor.extents, tensor.payload.range.bytes});
    out.admission = check_block_drafter(contract, out.config, inventory(out.config), tensors);
    return out;
}

}  // namespace strix::spec::dflash

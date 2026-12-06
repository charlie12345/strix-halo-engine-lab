#pragma once
// strix-hip-decode-token --image-rows: one image of a Qwen prompt. The rows file (strix-qwen4-vision encode) carries
// the projected rows, FILE.grid the merged grid; the prompt carries the image placeholder run (strix-qwen4-vision
// expand). For the whole run: the token-embedding launches take the image rows at the run's positions
// (ScopedHipEmbedRows) and every QSA rotary site takes the multi-axis rows (ScopedQwenMropeRows) of the KV-aligned
// positions (strix/vision/mrope.hpp), native rows (bit-equal) past the prompt. Eager execution only.
#include "strix/hip_embedding_launcher.hpp"
#include "strix/hip_qwen_rotary_table.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/session/embed_rows_file.hpp"
#include "strix/vision/mrope.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::decode_cli {

class QwenImagePrompt {
public:
    QwenImagePrompt(const std::string& path, std::span<const std::uint32_t> tokens, std::uint32_t hidden, std::uint64_t context,
                    float theta, std::uint32_t rotary_dim) {
        namespace md = model_data::qwen4_35b_a3b;
        const session::EmbedRows rows = session::read_embed_rows_file(path, hidden);
        if (rows.real_token_id != static_cast<std::uint32_t>(md::vision::image_token_id))
            throw std::invalid_argument("--image-rows: the rows stand for token " + std::to_string(rows.real_token_id));
        // The merged grid (strix-qwen4-vision writes FILE.grid: "rows columns"); row i sits at (0, i / columns, i % columns).
        std::uint64_t grid_h = 0, grid_w = 0;
        {
            std::ifstream g(path + ".grid");
            if (!(g >> grid_h >> grid_w) || grid_h == 0 || grid_w == 0 || grid_h * grid_w != rows.rows)
                throw std::invalid_argument("--image-rows: missing or inconsistent " + path + ".grid");
        }
        // The one placeholder run of the prompt.
        std::size_t first = tokens.size(), count = 0;
        for (std::size_t i = 0; i < tokens.size(); ++i)
            if (tokens[i] == rows.real_token_id) {
                if (first == tokens.size()) first = i;
                else if (i != first + count) throw std::invalid_argument("--image-rows: one image run per prompt");
                ++count;
            }
        if (count != rows.rows) throw std::invalid_argument("--image-rows: the prompt holds " + std::to_string(count) +
                                                            " image tokens, the file " + std::to_string(rows.rows) + " rows");
        if (context < tokens.size() || context > (std::uint64_t{1} << 24)) throw std::invalid_argument("--image-rows: context");
        vision::SpanLayout layout;
        layout.role.assign(rows.rows, vision::SpanLayout::Role::image);
        for (std::uint32_t r = 0; r < rows.rows; ++r)
            layout.lm_pos.push_back({0U, static_cast<std::uint32_t>(r / grid_w), static_cast<std::uint32_t>(r % grid_w)});
        const vision::MropeSpan span{first, &layout};
        const vision::MropePositions m = vision::mrope_positions(tokens.size(), std::span<const vision::MropeSpan>(&span, 1));
        auto positions = vision::mrope_kv_aligned(m);
        for (std::uint64_t p = positions.size(); p < context; ++p) {
            const auto v = static_cast<std::int64_t>(p);
            positions.push_back({v, v, v});
        }
        const vision::MropeSections sections{{static_cast<unsigned>(md::rope::sections[0]), static_cast<unsigned>(md::rope::sections[1]),
                                              static_cast<unsigned>(md::rope::sections[2])}, md::rope::interleaved};
        mrope_ = std::make_unique<QwenMropeRows>(positions, vision::mrope_axis_table<32>(sections), theta, rotary_dim, nullptr);
        if (hipMalloc(&device_rows_, rows.data.size() * sizeof(std::uint16_t)) != hipSuccess ||
            hipMemcpy(device_rows_, rows.data.data(), rows.data.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice) != hipSuccess)
            throw std::runtime_error("--image-rows: device upload");
        override_.rows = static_cast<const std::uint16_t*>(device_rows_);
        override_.first_position = first;
        override_.count = rows.rows;
        override_.width = rows.width;
        override_.token = rows.real_token_id;
        rows_scope_ = std::make_unique<ScopedHipEmbedRows>(override_);
        mrope_scope_ = std::make_unique<ScopedQwenMropeRows>(*mrope_);
        std::fprintf(stderr, "image rows: %u rows at prompt index %zu, grid %ux%u, rotary delta %lld\n", rows.rows, first,
                     layout.lm_pos.back()[1] + 1U, layout.lm_pos.back()[2] + 1U, static_cast<long long>(m.delta));
    }
    ~QwenImagePrompt() {
        mrope_scope_.reset();
        rows_scope_.reset();
        (void)hipDeviceSynchronize();
        if (device_rows_) (void)hipFree(device_rows_);
    }
    QwenImagePrompt(const QwenImagePrompt&) = delete;
    QwenImagePrompt& operator=(const QwenImagePrompt&) = delete;

private:
    std::unique_ptr<QwenMropeRows> mrope_;
    void* device_rows_ = nullptr;
    HipEmbedRowsOverride override_{};
    std::unique_ptr<ScopedHipEmbedRows> rows_scope_;
    std::unique_ptr<ScopedQwenMropeRows> mrope_scope_;
};

}  // namespace strix::decode_cli

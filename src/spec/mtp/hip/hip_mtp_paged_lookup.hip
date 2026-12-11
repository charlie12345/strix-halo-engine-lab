#include "strix/spec/mtp/hip_mtp_paged_lookup.hpp"

#include "spec/lookup/paged_lookup_engine_hip.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix {
namespace {
namespace engine = lookup::paged_engine;

class HipPagedLookupDevice final : public engine::DraftDevice {
public:
    explicit HipPagedLookupDevice(const engine::Config& config)
        : mirror_(engine::size(config), config.slots) {
        if (mirror_.status() != hipSuccess)
            throw std::runtime_error(std::string("paged lookup device images: ") + hipGetErrorString(mirror_.status()));
        if (const hipError_t error = hipStreamCreate(&stream_); error != hipSuccess)
            throw std::runtime_error(std::string("paged lookup device stream: ") + hipGetErrorString(error));
    }
    HipPagedLookupDevice(const HipPagedLookupDevice&) = delete;
    HipPagedLookupDevice& operator=(const HipPagedLookupDevice&) = delete;
    ~HipPagedLookupDevice() override {
        if (stream_ == nullptr) return;
        // A queued append still reads the images the mirror frees after this body.
        static_cast<void>(hipStreamSynchronize(stream_));
        static_cast<void>(hipStreamDestroy(stream_));
    }

    [[nodiscard]] std::uint32_t commit_stride() const noexcept override { return engine::hip::kCommitStride; }
    [[nodiscard]] bool upload(const engine::PagedLookupEngineAdapter& adapter, std::uint32_t slot) override {
        return mirror_.upload_slot(adapter, slot, stream_) == hipSuccess;
    }
    [[nodiscard]] bool commit(const engine::PagedLookupEngineAdapter& adapter,
        std::span<const engine::LaneTokens> lanes) override {
        commits_.clear();
        commits_.reserve(lanes.size());
        for (const auto& lane : lanes) commits_.push_back({lane.slot, lane.tokens});
        return mirror_.enqueue_commit(adapter, commits_, stream_) == hipSuccess;
    }
    [[nodiscard]] bool query(std::span<const engine::Lane> lanes, std::span<lookup::paged::Proposal> proposals) override {
        if (mirror_.enqueue_query(lanes, stream_) != hipSuccess) return false;
        return mirror_.download(proposals, stream_) == hipSuccess;
    }

private:
    // Declared before the stream handle is used: the destructor body runs first, then the mirror frees its images.
    engine::hip::DeviceMirror mirror_;
    hipStream_t stream_ = nullptr;
    std::vector<engine::hip::LaneCommit> commits_;
};
} // namespace

std::unique_ptr<lookup::paged_engine::DraftDevice> make_hip_paged_lookup_device(
    const lookup::paged_engine::Config& config) {
    return std::make_unique<HipPagedLookupDevice>(config);
}

std::shared_ptr<lookup::paged_engine::PagedLookupDraft> make_hip_paged_lookup_draft(
    const lookup::paged_engine::PagedLookupDraft::Options& options) {
    std::unique_ptr<engine::DraftDevice> device;
    try {
        device = make_hip_paged_lookup_device(options.config);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "paged lookup: %s; the host statement serves this run (emitted ids are unchanged)\n",
            error.what());
    }
    return std::make_shared<engine::PagedLookupDraft>(options, std::move(device));
}

} // namespace strix

#pragma once

#include "strix/spec/verify/device_window_accept.hpp"
#include <memory>
#include <span>

namespace strix {

struct HipGreedyRowsReply;

struct HipMtpDeviceSeed {
    std::shared_ptr<const std::uint32_t> input;
    std::uint64_t position = 0;
    std::uint32_t token = 0;
};

[[nodiscard]] bool hip_mtp_device_accept_enabled();

class HipMtpDeviceAccept final : public std::enable_shared_from_this<HipMtpDeviceAccept> {
public:
    HipMtpDeviceAccept();
    ~HipMtpDeviceAccept();
    HipMtpDeviceAccept(const HipMtpDeviceAccept&) = delete;
    HipMtpDeviceAccept& operator=(const HipMtpDeviceAccept&) = delete;

    [[nodiscard]] static bool fits(std::size_t drafts, std::size_t stops) noexcept;
    // Called after the head's greedy reduction has been enqueued. The owner
    // keeps the mapped replies and deferred GDN control alive through collect.
    void enqueue(const HipGreedyRowsReply*, const GdnWindowControl*, void* stream,
        std::uint64_t position, std::uint32_t pending, std::span<const std::uint32_t> drafts,
        std::uint32_t rows, std::uint32_t budget, std::span<const std::uint32_t> stops);
    // Transfer on the target stream so collect shares its completion fence.
    void enqueue_resident(const HipGreedyRowsReply*,const GdnWindowControl*,void* stream,
        std::uint64_t position,std::uint32_t pending,const std::uint32_t* drafts,std::uint32_t draft_count,
        std::uint32_t rows,std::uint32_t budget,std::span<const std::uint32_t> stops);
    [[nodiscard]] const spec::DeviceWindowAcceptPlan& collect();
    [[nodiscard]] HipMtpDeviceSeed seed(std::uint32_t keep);

private:
    void enqueue_impl(const HipGreedyRowsReply*,const GdnWindowControl*,void*,std::uint64_t,
        std::uint32_t,std::span<const std::uint32_t>,const std::uint32_t*,std::uint32_t,
        std::uint32_t,std::uint32_t,std::span<const std::uint32_t>);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strix

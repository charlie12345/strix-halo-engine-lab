#include <hip/hip_runtime.h>

#include "strix/spec/mtp/hip_mtp_device_accept.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_generation_output.hpp"

#include <algorithm>
#include <stdexcept>

namespace strix {
namespace {

constexpr std::size_t max_stops = 16U;

struct AcceptArgs {
    std::uint64_t position;
    std::uint32_t drafts[hip_greedy_rows_max];
    std::uint32_t stops[max_stops];
    std::uint32_t pending, draft_count, stop_count, rows, budget;
};

struct AcceptRows {
    const AcceptArgs& args;
    const HipGreedyRowsReply* target;

    struct Pair { std::uint32_t first, second; };

    __host__ __device__ Pair operator()(std::size_t row) const {
        return {args.drafts[row], target[row].token};
    }
};

__global__ void mtp_accept_greedy_window(const AcceptArgs* args, const HipGreedyRowsReply* replies,
    const GdnWindowControl* gdn, spec::DeviceWindowAcceptPlan* result) {
    const spec::DeviceWindowStops stop{args->stops, args->stop_count};
    *result = spec::plan_device_window_accept(args->position, args->draft_count, args->rows, args->budget,
        stop(args->pending), gdn ? *gdn : GdnWindowControl{}, AcceptRows{*args, replies}, stop);
}

} // namespace

struct HipMtpDeviceAccept::Impl {
    hipStream_t transfer = nullptr;
    hipEvent_t produced = nullptr, transferred = nullptr;
    spec::DeviceWindowAcceptPlan* device = nullptr;
    spec::DeviceWindowAcceptPlan* host = nullptr;
    AcceptArgs* host_args = nullptr;
    const AcceptArgs* device_args = nullptr;
    bool queued = false;

    ~Impl() {
        if (transfer) (void)hipStreamSynchronize(transfer);
        if (transferred) (void)hipEventDestroy(transferred);
        if (produced) (void)hipEventDestroy(produced);
        if (transfer) (void)hipStreamDestroy(transfer);
        if (host_args) (void)hipHostFree(host_args);
        if (host) (void)hipHostFree(host);
        if (device) (void)hipFree(device);
    }
};

bool hip_mtp_device_accept_enabled() {
    static const bool enabled = envcfg::flag("STRIX_MTP_DEVICE_ACCEPT", false, EnvFlagMatch::exact);
    return enabled;
}

HipMtpDeviceAccept::HipMtpDeviceAccept() : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    hip_check(hipStreamCreateWithFlags(&p.transfer, hipStreamNonBlocking), "MTP acceptance transfer stream");
    hip_check(hipEventCreateWithFlags(&p.produced, hipEventDisableTiming), "MTP acceptance producer event");
    hip_check(hipEventCreateWithFlags(&p.transferred, hipEventDisableTiming), "MTP acceptance transfer event");
    void* device = nullptr;
    hip_check(hipMalloc(&device, sizeof(*p.device)), "MTP acceptance device plan");
    p.device = static_cast<spec::DeviceWindowAcceptPlan*>(device);
    void* host = nullptr;
    hip_check(hipHostMalloc(&host, sizeof(*p.host), hipHostMallocDefault), "MTP acceptance pinned plan");
    p.host = static_cast<spec::DeviceWindowAcceptPlan*>(host);
    void* args = nullptr;
    hip_check(hipHostMalloc(&args, sizeof(AcceptArgs), hipHostMallocMapped | hipHostMallocCoherent),
        "MTP acceptance mapped inputs");
    p.host_args = static_cast<AcceptArgs*>(args);
    void* device_args = nullptr;
    hip_check(hipHostGetDevicePointer(&device_args, args, 0), "MTP acceptance input view");
    p.device_args = static_cast<const AcceptArgs*>(device_args);
}

HipMtpDeviceAccept::~HipMtpDeviceAccept() = default;

bool HipMtpDeviceAccept::fits(std::size_t drafts, std::size_t stops) noexcept {
    return drafts < hip_greedy_rows_max && stops <= max_stops;
}

void HipMtpDeviceAccept::enqueue(const HipGreedyRowsReply* replies, const GdnWindowControl* gdn,
    void* stream, std::uint64_t position, std::uint32_t pending, std::span<const std::uint32_t> drafts,
    std::uint32_t rows, std::uint32_t budget, std::span<const std::uint32_t> stops) {
    auto& p = *impl_;
    if (p.queued || !replies || !stream || rows == 0U || rows > hip_greedy_rows_max ||
        budget == 0U || !fits(drafts.size(), stops.size()))
        throw std::invalid_argument("MTP device acceptance requires a fresh bounded greedy window");
    auto& args = *p.host_args;
    args = {};
    args.position = position;
    args.pending = pending;
    args.rows = rows;
    args.budget = budget;
    args.draft_count = static_cast<std::uint32_t>(drafts.size());
    args.stop_count = static_cast<std::uint32_t>(stops.size());
    std::copy(drafts.begin(), drafts.end(), args.drafts);
    std::copy(stops.begin(), stops.end(), args.stops);
    void* device_replies = nullptr;
    hip_check(hipHostGetDevicePointer(&device_replies, const_cast<HipGreedyRowsReply*>(replies), 0),
        "MTP acceptance mapped greedy replies");
    const auto work = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(mtp_accept_greedy_window, dim3(1), dim3(1), 0, work, p.device_args,
        static_cast<const HipGreedyRowsReply*>(device_replies), gdn, p.device);
    hip_check(hipGetLastError(), "MTP acceptance kernel");
    hip_check(hipEventRecord(p.produced, work), "record MTP acceptance production");
    hip_check(hipStreamWaitEvent(p.transfer, p.produced, 0), "wait for MTP acceptance production");
    hip_check(hipMemcpyAsync(p.host, p.device, sizeof(*p.host), hipMemcpyDeviceToHost, p.transfer),
        "transfer MTP acceptance plan");
    hip_check(hipEventRecord(p.transferred, p.transfer), "record MTP acceptance transfer");
    p.queued = true;
}

const spec::DeviceWindowAcceptPlan& HipMtpDeviceAccept::collect() {
    auto& p = *impl_;
    if (!p.queued) throw std::logic_error("MTP device acceptance has no pending plan");
    hip_check(hipEventSynchronize(p.transferred), "complete MTP acceptance transfer");
    p.queued = false;
    return *p.host;
}

HipMtpDeviceSeed HipMtpDeviceAccept::seed(std::uint32_t keep) {
    const auto& p = *impl_;
    if (p.queued || !spec::can_use_device_window_seed(*p.host, keep)) return {};
    return {{shared_from_this(), &p.device->next_input}, p.host->next_position, p.host->next_input};
}

} // namespace strix

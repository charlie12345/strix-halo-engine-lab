#include <hip/hip_runtime.h>

#include "strix/spec/mtp/hip_mtp_device_accept.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_generation_output.hpp"
#include "strix/host_phase_timing.hpp"

#include <algorithm>
#include <stdexcept>

namespace strix {
namespace {

constexpr std::size_t max_stops = 16U;

struct AcceptArgs {
    std::uint64_t position, epoch;
    const std::uint32_t* resident_drafts;
    std::uint32_t drafts[hip_greedy_rows_max];
    std::uint32_t stops[max_stops];
    std::uint32_t pending, draft_count, stop_count, rows, budget;
};

struct AcceptRows {
    const AcceptArgs& args;
    const HipGreedyRowsReply* target;

    struct Pair { std::uint32_t first, second; };

    __host__ __device__ Pair operator()(std::size_t row) const {
        // The bonus row has a target reply and no corresponding draft word.
        const auto* drafts = args.resident_drafts ? args.resident_drafts : args.drafts;
        return {row < args.draft_count ? drafts[row] : 0U,target[row].token};
    }
};

__global__ void mtp_accept_greedy_window(const AcceptArgs* args, const HipGreedyRowsReply* replies,
    const GdnRowSpanControl* gdn, spec::MtpContinuationPacket* result) {
    const spec::DeviceWindowStops stop{args->stops, args->stop_count};
    const auto plan = spec::plan_device_window_accept(args->position, args->draft_count, args->rows, args->budget,
        stop(args->pending), gdn ? *gdn : GdnRowSpanControl{}, AcceptRows{*args, replies}, stop);
    *result = {plan, args->epoch, plan.next_position - static_cast<std::uint64_t>(plan.next_position != 0U)};
}

} // namespace

struct HipMtpDeviceAccept::Impl {
    hipStream_t transfer = nullptr;
    hipEvent_t produced = nullptr, transferred = nullptr;
    spec::MtpContinuationPacket* device = nullptr;
    spec::MtpContinuationPacket* host = nullptr;
    AcceptArgs* host_args = nullptr;
    const AcceptArgs* device_args = nullptr;
    bool queued = false, joined = false;

    ~Impl() {
        if (joined && queued) (void)hipEventSynchronize(transferred);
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
    static const bool enabled = envcfg::flag("STRIX_MTP_DEVICE_ACCEPT",
        spec::mtp_deferred_default_on(spec::MtpRotaryInput::yarn()), EnvFlagMatch::exact);
    return enabled;
}

HipMtpDeviceAccept::HipMtpDeviceAccept() : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    hip_check(hipStreamCreateWithFlags(&p.transfer, hipStreamNonBlocking), "MTP acceptance transfer stream");
    hip_check(hipEventCreateWithFlags(&p.produced, hipEventDisableTiming), "MTP acceptance producer event");
    hip_check(hipEventCreateWithFlags(&p.transferred, hipEventDisableTiming), "MTP acceptance transfer event");
    void* device = nullptr;
    hip_check(hipMalloc(&device, sizeof(*p.device)), "MTP acceptance device plan");
    p.device = static_cast<spec::MtpContinuationPacket*>(device);
    void* host = nullptr;
    hip_check(hipHostMalloc(&host, sizeof(*p.host), hipHostMallocDefault), "MTP acceptance pinned plan");
    p.host = static_cast<spec::MtpContinuationPacket*>(host);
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

void HipMtpDeviceAccept::enqueue(const HipGreedyRowsReply* replies, const GdnRowSpanControl* gdn,
    void* stream, std::uint64_t position, std::uint32_t pending, std::span<const std::uint32_t> drafts,
    std::uint32_t rows, std::uint32_t budget, std::span<const std::uint32_t> stops, std::uint64_t epoch) {
    enqueue_impl(replies,gdn,stream,position,pending,drafts,nullptr,static_cast<std::uint32_t>(drafts.size()),
        rows,budget,stops,epoch);
}
void HipMtpDeviceAccept::enqueue_resident(const HipGreedyRowsReply* replies,const GdnRowSpanControl* gdn,
    void* stream,std::uint64_t position,std::uint32_t pending,const std::uint32_t* drafts,std::uint32_t count,
    std::uint32_t rows,std::uint32_t budget,std::span<const std::uint32_t> stops, std::uint64_t epoch) {
    if(!drafts) throw std::invalid_argument("MTP resident acceptance needs device proposals");
    enqueue_impl(replies,gdn,stream,position,pending,{},drafts,count,rows,budget,stops,epoch);
}
void HipMtpDeviceAccept::enqueue_impl(const HipGreedyRowsReply* replies,const GdnRowSpanControl* gdn,
    void* stream,std::uint64_t position,std::uint32_t pending,std::span<const std::uint32_t> drafts,
    const std::uint32_t* resident,std::uint32_t count,std::uint32_t rows,std::uint32_t budget,
    std::span<const std::uint32_t> stops, std::uint64_t epoch) {
    auto& p = *impl_;
    if (p.queued || !replies || !stream || rows == 0U || rows > hip_greedy_rows_max ||
        budget == 0U || !fits(count, stops.size()) || (!resident && count!=drafts.size()))
        throw std::invalid_argument("MTP device acceptance requires a fresh bounded greedy window");
    auto& args = *p.host_args;
    args = {};
    args.position = position;
    args.epoch = epoch;
    args.pending = pending;
    args.rows = rows;
    args.budget = budget;
    args.resident_drafts = resident;
    args.draft_count = count;
    args.stop_count = static_cast<std::uint32_t>(stops.size());
    std::copy(drafts.begin(), drafts.end(), args.drafts);
    std::copy(stops.begin(), stops.end(), args.stops);
    void* device_replies = nullptr;
    hip_check(hipHostGetDevicePointer(&device_replies, const_cast<HipGreedyRowsReply*>(replies), 0),
        "MTP acceptance mapped greedy replies");
    const auto work = static_cast<hipStream_t>(stream);
    try {
        hipLaunchKernelGGL(mtp_accept_greedy_window, dim3(1), dim3(1), 0, work, p.device_args,
            static_cast<const HipGreedyRowsReply*>(device_replies), gdn, p.device);
        hip_check(hipGetLastError(), "MTP acceptance kernel");
        p.joined = resident && !epoch;
        const auto readback = p.joined ? work : p.transfer;
        if (!p.joined) {
            hip_check(hipEventRecord(p.produced, work), "record MTP acceptance production");
            hip_check(hipStreamWaitEvent(readback, p.produced, 0), "wait for MTP acceptance production");
        }
        hip_check(hipMemcpyAsync(p.host, p.device, sizeof(*p.host), hipMemcpyDeviceToHost, readback),
            "transfer MTP acceptance plan");
        hip_check(hipEventRecord(p.transferred, readback), "record MTP acceptance transfer");
        p.queued = true;
        if (epoch) host_phase_mark("7a MTP epoch D2H submitted");
    } catch (...) {
        // A submission failure before the producer event was recorded can
        // still leave the kernel reading args and the verifier's buffers.
        (void)hipStreamSynchronize(work);
        (void)hipStreamSynchronize(p.transfer);
        throw;
    }
}

bool HipMtpDeviceAccept::ready_for_reuse() {
    auto& p = *impl_;
    if (!p.queued) return true;
    const auto status = hipEventQuery(p.transferred);
    if (status == hipErrorNotReady) return false;
    hip_check(status, "retire unreferenced MTP continuation packet");
    p.queued = false;
    return true;
}

void HipMtpDeviceAccept::wait_for_packet(void* stream, void* target_event) const {
    const auto event = target_event ? static_cast<hipEvent_t>(target_event) : impl_->produced;
    hip_check(hipStreamWaitEvent(static_cast<hipStream_t>(stream), event, 0),
        "wait for MTP continuation packet");
}

const spec::DeviceWindowAcceptPlan& HipMtpDeviceAccept::collect() { return collect_packet().plan; }

const spec::MtpContinuationPacket& HipMtpDeviceAccept::collect_packet() {
    auto& p = *impl_;
    if (!p.queued) throw std::logic_error("MTP device acceptance has no pending plan");
    if (!p.joined) hip_check(hipEventSynchronize(p.transferred), "complete MTP acceptance transfer");
    p.queued = false;
    return *p.host;
}

HipMtpDeviceSeed HipMtpDeviceAccept::seed(std::uint32_t keep) {
    const auto& p = *impl_;
    if (p.queued || !spec::can_use_device_window_seed(p.host->plan, keep)) return {};
    HipMtpDeviceSeed out;
    out.input = {shared_from_this(), &p.device->plan.next_input};
    out.position = p.host->plan.next_position;
    out.token = p.host->plan.next_input;
    return out;
}

HipMtpDeviceSeed HipMtpDeviceAccept::continuation(spec::MtpContinuationPacket expected,
    std::uint32_t keep, bool check_bank) {
    if (!impl_->queued || !expected.epoch) throw std::logic_error("MTP continuation requires pending epoch feedback");
    HipMtpDeviceSeed out;
    out.feedback = shared_from_this();
    out.expected = expected;
    out.check_bank = check_bank;
    if (spec::can_use_device_window_seed(expected.plan, keep)) {
        out.packet = {out.feedback, impl_->device};
        out.position = expected.plan.next_position;
        out.token = expected.plan.next_input;
    }
    return out;
}

void HipMtpDeviceSeed::collect_feedback() const {
    if (!feedback) return;
    if (!spec::mtp_continuation_agrees(feedback->collect_packet(), expected, check_bank))
        throw std::logic_error("MTP epoch feedback disagrees with the committed frontier");
    host_phase_mark("8 MTP epoch D2H collected");
}

} // namespace strix

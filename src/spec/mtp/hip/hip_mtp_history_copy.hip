#include <hip/hip_runtime.h>

#include "strix/spec/mtp/hip_mtp_history_copy.hpp"
#include "strix/hip_check.hpp"

#include <chrono>
#include <new>

namespace strix {
namespace {

struct HistoryCopyMailbox {
    lookup::HistoryCopyRing history;
    lookup::HistoryCopyProposal proposal;
};

constexpr unsigned int history_threads = 128U;

__global__ void mtp_history_copy(HistoryCopyMailbox* mailbox, std::uint32_t pending, std::uint32_t room) {
    const lookup::HistoryCopyQuery query{mailbox->history, pending};
    __shared__ unsigned int newest, common_rows;
    if (threadIdx.x == 0) {
        newest = 0;
        common_rows = room;
    }
    __syncthreads();
    unsigned int last = 0;
    for (unsigned int source = threadIdx.x; source < query.sources(); source += history_threads)
        if (query.matches(source)) last = source + 1U;
    if (last) atomicMax(&newest, last);
    __syncthreads();
    if (!newest) {
        if (threadIdx.x == 0) mailbox->proposal.count = 0;
        return;
    }
    auto rows = room;
    for (unsigned int source = threadIdx.x; source < query.sources(); source += history_threads)
        if (query.matches(source)) rows = query.agrees(source, newest - 1U, rows);
    if (rows < room) atomicMin(&common_rows, rows);
    __syncthreads();
    if (threadIdx.x == 0) query.copy(newest - 1U, common_rows, mailbox->proposal);
}

} // namespace

struct HipMtpHistoryCopy::Impl {
    hipStream_t stream = nullptr;
    HistoryCopyMailbox* host = nullptr;
    HistoryCopyMailbox* device = nullptr;
    lookup::HistoryCopyLedger ledger;

    ~Impl() {
        if (stream) {
            (void)hipStreamSynchronize(stream);
            (void)hipStreamDestroy(stream);
        }
        if (host) (void)hipHostFree(host);
    }
};

HipMtpHistoryCopy::HipMtpHistoryCopy(std::span<const std::uint32_t> prompt) : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    hip_check(hipStreamCreateWithFlags(&p.stream, hipStreamNonBlocking), "MTP history copy stream");
    void* host = nullptr;
    hip_check(hipHostMalloc(&host, sizeof(HistoryCopyMailbox), hipHostMallocMapped | hipHostMallocCoherent),
        "MTP history copy mapped ring");
    p.host = ::new (host) HistoryCopyMailbox{};
    void* device = nullptr;
    hip_check(hipHostGetDevicePointer(&device, host, 0), "MTP history copy device view");
    p.device = static_cast<HistoryCopyMailbox*>(device);
    p.host->history.append(prompt);
}

HipMtpHistoryCopy::~HipMtpHistoryCopy() = default;

lookup::HistoryCopyProposal HipMtpHistoryCopy::propose(std::uint32_t pending, std::uint32_t room,
    std::span<const std::uint32_t> stops, bool priority) {
    auto& p = *impl_;
    if (!p.ledger.may_probe({p.host->history, pending}, room, priority)) return {};
    const auto start = std::chrono::steady_clock::now();
    hipLaunchKernelGGL(mtp_history_copy, dim3(1), dim3(history_threads), 0, p.stream, p.device,
        pending, std::min(room, lookup::max_draft));
    hip_check(hipGetLastError(), "MTP history copy launch");
    hip_check(hipStreamSynchronize(p.stream), "MTP history copy admission");
    auto proposal = p.host->proposal;
    proposal.stop_at(stops);
    p.ledger.proposed(proposal.count,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    return proposal;
}

void HipMtpHistoryCopy::finish(std::uint32_t pending, std::span<const std::uint32_t> emitted,
    std::uint32_t verified, std::uint32_t accepted) noexcept {
    auto& p = *impl_;
    p.ledger.finish(p.host->history, pending, emitted, verified, accepted);
}

void HipMtpHistoryCopy::cancel() noexcept { impl_->ledger.cancel(); }

const lookup::HistoryCopyStats& HipMtpHistoryCopy::stats() const noexcept { return impl_->ledger.stats(); }

} // namespace strix

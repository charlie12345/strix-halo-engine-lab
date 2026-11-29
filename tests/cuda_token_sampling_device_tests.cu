#include "strix/cuda/token_sampling_device.hpp"
#include "strix/device/runtime.hpp"
#include "strix/session/draft_verify_runner.hpp"
#include "../src/core/pointwise.hpp"
#include "../src/spec/dflash_rows.hpp"
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <stdexcept>

namespace {
constexpr unsigned kDefaultCases = 96U;

void resident_verify_cases() {
    using namespace strix;
    using device::native::Buffer;
    using device::native::check;
    namespace rows = spec::dflash::row_ops;
    constexpr std::uint32_t width = 4U;
    constexpr std::uint32_t vocabulary = 6U;
    constexpr TokenSamplingPolicy policy{0.6F, 4U, 0.9F, 0.0F, 513U};
    const std::array<std::uint32_t, 4> candidates{3U, 2U, 4U, 1U};
    const std::array<float, 8> scores{0.8F, 0.0F, 0.0F, 0.0F, -0.5F, 0.5F, 0.2F, -0.1F};
    const std::array<float, width * vocabulary> logits{
        0.0F, 1.0F, 1.0F, 1.0F, 0.7F, 0.2F,
        0.0F, -0.1F, 0.2F, 0.3F, 0.8F, 1.1F,
        0.0F, 0.4F, 1.1F, 0.0F, 0.0F, 0.5F,
        0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    Buffer<exec::ResidentDraftVerifyInput> input(1U);
    Buffer<exec::ResidentDraftVerifyOutput> output(1U);
    Buffer<ResidentTokenDraftBatch> proposal(1U);
    Buffer<session::ResidentVerifyMetadata> metadata(1U);
    Buffer<std::uint32_t> picked(2U), q_ids(candidates.size()), device_candidates(candidates.size());
    Buffer<double> q_probs(candidates.size());
    Buffer<float> edges(scores.size()), device_logits(logits.size());
    Buffer<unsigned> error(1U);
    CudaTokenSamplerDevice sampler(vocabulary, width);
    check(cudaMemcpy(device_candidates.data(), candidates.data(), sizeof(candidates), cudaMemcpyHostToDevice), "test candidate upload");
    check(cudaMemcpy(edges.data(), scores.data(), sizeof(scores), cudaMemcpyHostToDevice), "test edge upload");
    check(cudaMemcpy(device_logits.data(), logits.data(), sizeof(logits), cudaMemcpyHostToDevice), "test logits upload");

    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "test verify stream");
    for (const auto mode : {SampledAcceptance::rejection, SampledAcceptance::coupled}) {
        const bool coupled = mode == SampledAcceptance::coupled;
        const auto enqueue = [&] {
            check(cudaMemsetAsync(error.data(), 0, sizeof(unsigned), stream), "test failure reset");
            const rows::SamplePath select{edges.data(), device_candidates.data(), 2U, 2U, vocabulary, 0.6,
                coupled, false, input.data(), picked.data(), q_ids.data(), q_probs.data(), proposal.data(), error.data()};
            check(core::pointwise::elements(1U, select, stream), "test sample proposal launch");
            cuda_prepare_resident_verify({.input = input.data(), .sampled_proposals = proposal.data(),
                .draft_failure = error.data(), .metadata = metadata.data(), .width = width, .draft_block = width}, stream);
            sampler.enqueue_resident(policy, mode, {input.data(), metadata.data(), proposal.data(), device_logits.data(),
                vocabulary, width, output.data()}, stream);
        };

        cudaGraph_t graph{};
        cudaGraphExec_t replay{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "test verify capture");
        enqueue();
        check(cudaStreamEndCapture(stream, &graph), "test verify end capture");
        check(cudaGraphInstantiate(&replay, graph, 0U), "test verify instantiate");
        check(cudaGraphDestroy(graph), "test verify graph destroy");
        for (std::uint32_t pass = 0; pass < 3U; ++pass) {
            const TokenSamplerOptions options{.acceptance = mode, .request_identity = 1U + pass};
            TokenSampler oracle(policy, options);
            exec::ResidentDraftVerifyInput value{.lease = {10U + pass, pass, pass + 1U},
                .rng_key = speculation_rng_detail::identity_key(oracle.rng_identity()),
                .frontier = 15U + pass * 9U, .anchor = 0U, .context = 64U, .remaining = 3U};
            std::array<std::uint32_t, 2> host_picks{};
            std::array<std::uint32_t, 4> host_ids{};
            std::array<double, 4> host_q{};
            ResidentTokenDraftBatch host_batch{};
            unsigned host_error = 0U;
            rows::SamplePath{scores.data(), candidates.data(), 2U, 2U, vocabulary, 0.6, coupled, false, &value,
                host_picks.data(), host_ids.data(), host_q.data(), &host_batch, &host_error}(0U);
            if (host_error != 0U) throw std::runtime_error("test host proposal failed");
            if (pass == 1U) {
                value.stops.ids[0] = host_picks[0];
                value.stop_count = 1U;
            }
            std::array<TokenDraft, 2> oracle_drafts{};
            for (std::size_t i = 0; i < oracle_drafts.size(); ++i) {
                const auto& row = host_batch.rows[i];
                oracle_drafts[i] = {row.position, row.token, make_token_distribution_from_probabilities(
                    {row.distribution.tokens, row.distribution.count}, {row.distribution.probabilities, row.distribution.count}), {}};
            }
            const auto expected = oracle.decide_rows(3U, value.frontier + 1U, oracle_drafts,
                std::span(value.stops.ids).first(value.stop_count), [&](std::uint32_t row) {
                    return std::span(logits).subspan(row * vocabulary, vocabulary);
                });
            exec::ResidentDraftVerifyOutput eager{}, captured{};
            check(cudaMemcpyAsync(input.data(), &value, sizeof(value), cudaMemcpyHostToDevice, stream), "test verify replay input");
            enqueue();
            check(cudaMemcpyAsync(&eager, output.data(), sizeof(eager), cudaMemcpyDeviceToHost, stream), "test eager output");
            check(cudaGraphLaunch(replay, stream), "test verify replay");
            check(cudaMemcpyAsync(&captured, output.data(), sizeof(captured), cudaMemcpyDeviceToHost, stream), "test replay output");
            std::array<double, 4> actual_q{};
            check(cudaMemcpyAsync(actual_q.data(), q_probs.data(), sizeof(actual_q), cudaMemcpyDeviceToHost, stream),
                  "test proposal readback");
            check(cudaStreamSynchronize(stream), "test verify completion");
            if (captured.keep != expected.size() || eager.keep != captured.keep || captured.frontier != value.frontier ||
                !exec::same_resident_pass(value.lease, captured.lease))
                throw std::runtime_error("resident verify result differs from the host prefix");
            for (std::size_t i = 0; i < expected.size(); ++i)
                if (captured.ids[i] != expected[i].token || eager.ids[i] != captured.ids[i])
                    throw std::runtime_error("resident verify token differs across host, eager and replay");
            for (std::size_t i = 0; i < actual_q.size(); ++i)
                if (std::abs(actual_q[i] - host_q[i]) > 1e-14)
                    throw std::runtime_error("resident proposal probability differs from the host");
        }
        if (!coupled) {
            exec::ResidentDraftVerifyInput stale{.lease = {90U, 1U, 3U}, .frontier = 12U, .anchor = 0U,
                .context = 64U, .remaining = 3U};
            exec::ResidentDraftVerifyOutput rejected{};
            check(cudaMemcpyAsync(input.data(), &stale, sizeof(stale), cudaMemcpyHostToDevice, stream), "test recycled lease");
            cuda_prepare_resident_verify({.input = input.data(), .sampled_proposals = proposal.data(),
                .metadata = metadata.data(), .width = width, .draft_block = width}, stream);
            sampler.enqueue_resident(policy, mode, {input.data(), metadata.data(), proposal.data(), device_logits.data(),
                vocabulary, width, output.data()}, stream);
            check(cudaMemcpyAsync(&rejected, output.data(), sizeof(rejected), cudaMemcpyDeviceToHost, stream),
                  "test stale proposal output");
            check(cudaStreamSynchronize(stream), "test stale proposal completion");
            if (rejected.status != exec::ResidentDraftVerifyStatus::invalid || rejected.keep != 0U)
                throw std::runtime_error("resident sampler consumed proposal state from a recycled slot");
        }
        check(cudaGraphExecDestroy(replay), "test verify replay destroy");
    }
    check(cudaStreamDestroy(stream), "test verify stream destroy");
}
}

#define STRIX_TEST_TARGET CudaTokenSamplerDevice
#define STRIX_TEST_DRAFT_SAMPLER CudaTokenDraftSamplerDevice
#define STRIX_TEST_DECIDE cuda_decide_token_for_testing
#define STRIX_TEST_DRAFT cuda_draft_for_testing
#define STRIX_TEST_RT(name) cuda##name
#define STRIX_TEST_RESIDENT_CASES resident_verify_cases

#include "token_sampling_device_cases.inl"

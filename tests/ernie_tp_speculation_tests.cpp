// ERNIE tensor-parallel pair decode with the drafter (include/strix/ernie/tp_speculation.hpp), host only: a fake TP device
// on each rank (it keeps its committed rows and refuses a window at the wrong position) and an in-memory symmetric swap.
// Checks: the drafted decode emits the ids of the plain greedy rounds (drafts with a rejected tail included), both ranks
// end every request at the same committed position after the same verify passes, rank 1 rewinds exactly like rank 0, and
// a second request on the same devices starts from a reset.
#include "strix/ernie/checkpoint.hpp"
#include "strix/ernie/tp_prefill_plan.hpp"
#include "strix/ernie/tp_serve.hpp"
#include "strix/ernie/tp_speculation.hpp"
#include "strix/spec/dspark/dspark_block_forward.hpp"

#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace pr = strix::ernie::pair;
namespace pround = strix::spec::pair_round;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

void checkpoint_consumer_coverage() {
    namespace ernie = strix::ernie;
    auto inventory = ernie::checkpoint_schema_inventory();
    const auto lead = ernie::tp_checkpoint_read_policy(0U, true);
    const auto follower = ernie::tp_checkpoint_read_policy(1U, true);
    const auto plain = ernie::tp_checkpoint_read_policy(0U, false);
    std::size_t drafter_tensors = 0;
    for (const auto& [name, tensor] : inventory.tensors) {
        const bool drafter = name.starts_with(ernie::dspark_declaration.tensors);
        drafter_tensors += drafter;
        if (!lead.has_consumer(tensor)) throw std::runtime_error("TP with drafter: no consumer for " + name);
        if (follower.has_consumer(tensor) != !drafter || plain.has_consumer(tensor) != !drafter)
            check(false, "TP target-only consumer disagrees for " + name);
    }
    check(drafter_tensors != 0 && drafter_tensors < inventory.tensors.size(), "schema includes target and drafter");
    std::cout << "TP checkpoint consumers: tensors=" << inventory.tensors.size() << " drafter=" << drafter_tensors << '\n';

    // Exercise the real read that failed on device, with one BF16 element from the schema's norm tensor.
    constexpr auto feature_norm = "model.mtp.feature_norm.weight";
    constexpr std::array bits{std::byte{0x00}, std::byte{0x3f}};  // 0.5 in little-endian BF16
    inventory.tensors.at(feature_norm).payload = {strix::weight::memory_source(bits, "tp-norm"), {0, bits.size()}};
    const ernie::CheckpointWeights weights(std::move(inventory), lead);
    float gain = 0.0F;
    weights.read(feature_norm, std::span(&gain, 1));
    check(gain == 0.5F, "TP drafter reads feature_norm");
}

constexpr std::uint32_t kPeriod = 8U;
std::uint32_t next_of(std::uint32_t id) { return (id + 1U) % kPeriod; }  // the fake model: greedy id after a row

// One rank's TP device: the rows it holds (the attention cache) and the passes it ran.
struct FakeTp {
    std::vector<std::uint32_t> rows;
    std::uint64_t passes = 0, rewinds = 0, resets = 0;
    void reset() {
        rows.clear();
        ++resets;
    }
    std::uint32_t step(std::span<const std::uint32_t> ids, unsigned position) {
        if (position != rows.size() || ids.empty()) throw std::logic_error("fake tp: prompt at the wrong position");
        rows.insert(rows.end(), ids.begin(), ids.end());
        ++passes;
        return next_of(ids.back());
    }
    void step_rows(std::span<const std::uint32_t> ids, unsigned position, std::span<std::uint32_t> top) {
        if (position != rows.size()) throw std::logic_error("fake tp: window at the wrong position");
        for (std::size_t i = 0; i < ids.size(); ++i) top[i] = next_of(ids[i]);
        rows.insert(rows.end(), ids.begin(), ids.end());
        ++passes;
    }
    void rewind(unsigned position) {
        if (position > rows.size()) throw std::logic_error("fake tp: rewind past the rows");
        rows.resize(position);
        ++rewinds;
    }
    void read_embedding(std::uint32_t, std::span<float> row) { std::fill(row.begin(), row.end(), 0.0F); }
};

void draft_after_prefill(std::uint32_t prompt_rows) {
    namespace ernie = strix::ernie;
    constexpr auto window = static_cast<std::uint32_t>(ernie::draft_data::attention::sliding_window);
    const auto first = prompt_rows - std::min(prompt_rows, window);
    const std::vector<std::uint32_t> prompt(prompt_rows, 3U);
    FakeTp target;
    struct DraftDevice {
        std::pair<unsigned, unsigned> projected;
        void append_context(unsigned first_row, unsigned rows) { projected = {first_row, rows}; }
        void run_block(std::span<const std::uint32_t>, unsigned position) {
            check(position == projected.first + projected.second, "draft block follows the projected context");
        }
        std::uint32_t select(unsigned, std::uint32_t prev) { return next_of(prev); }
    } device{};
    const auto& policy = ernie::dspark_block_policy;
    strix::spec::dspark::BlockForwardBinding binding(
        device, policy, static_cast<unsigned>(ernie::draft_data::drafter::policy::context_positions));
    pr::FollowerDraft hooks;
    hooks.start = [&](std::uint32_t rows) {
        check(rows == prompt_rows && target.rows.empty(), "attach the drafter before prefill");
        binding.reset(first);
        return true;
    };
    hooks.keep = [&](std::uint32_t position, std::uint32_t rows) {
        check(position == 0U && rows == prompt_rows && target.rows == prompt, "commit after the target prefills");
        binding.committed(position + rows - first, first);
    };
    hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t position, std::span<std::uint32_t> ids) {
        check(position == prompt_rows && anchor == next_of(prompt.back()), "the first greedy id anchors the next row");
        strix::spec::ParallelBlockDrafter drafter(policy, binding);
        drafter.start(anchor, position);
        std::vector<std::uint32_t> out;
        drafter.draft({}, static_cast<std::uint32_t>(ids.size()), out);
        std::ranges::copy(out, ids.begin());
    };
    pr::TpSlot slot(target, {}, std::move(hooks), true);
    const auto anchor = slot.prefill_slot_first(0U, prompt, true);
    std::vector<std::uint32_t> ids;
    slot.propose(anchor, 1U, ids);
    check(ids == std::vector{next_of(anchor)}, "first DSpark proposal after TP prefill");
    check(device.projected == std::pair{first, prompt_rows - first}, "project exactly the retained prompt taps");
}

// The symmetric swap of two in-process ranks.
struct Swap {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::uint8_t>> box[2];
    pround::Exchange side(unsigned rank) {
        return [this, rank](const std::uint8_t* mine, std::uint8_t* peer) {
            std::unique_lock lock(m);
            box[1U - rank].emplace_back(mine, mine + pround::kMessageBytes);
            cv.notify_all();
            cv.wait(lock, [&] { return !box[rank].empty(); });
            std::copy(box[rank].front().begin(), box[rank].front().end(), peer);
            box[rank].pop_front();
        };
    }
};

struct Run {
    std::vector<std::uint32_t> ids;
    pr::LeadResult lead;
    pround::FollowResult follow;
};

Run run(FakeTp& r0, FakeTp& r1, std::span<const std::uint32_t> prompt, std::uint32_t tokens, pr::FollowerDraft draft,
        std::string_view mode) {
    Swap swap;
    Run out;
    std::exception_ptr failed;
    std::thread follower([&] {
        try {
            out.follow = pr::tp_follow(r1, swap.side(1U), prompt);
        } catch (...) {
            failed = std::current_exception();
        }
    });
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = tokens;
    request.context = 4096U;
    request.publish = [&](std::span<const std::uint32_t> t) {
        out.ids.insert(out.ids.end(), t.begin(), t.end());
        return true;
    };
    try {
        out.lead = pr::tp_generate(r0, swap.side(0U), std::move(draft), request, mode, pr::kVerifyRows - 1U);
    } catch (...) {
        follower.join();
        throw;
    }
    follower.join();
    if (failed) std::rethrow_exception(failed);
    return out;
}

void drafted_equals_plain() {
    std::vector<std::uint32_t> prompt(40U);
    for (std::uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 5U) % kPeriod;
    constexpr std::uint32_t tokens = 90U;
    std::vector<std::uint32_t> want{next_of(prompt.back())};
    while (want.size() < tokens) want.push_back(next_of(want.back()));

    FakeTp a0, a1;
    const auto plain = run(a0, a1, prompt, tokens, {}, "off");
    check(plain.ids == want, "plain TP rounds emit the greedy ids");
    check(a0.rows == a1.rows && a0.passes == a1.passes, "plain: both ranks hold the same rows after the same passes");

    std::uint32_t proposals = 0, kept = 0;
    pr::FollowerDraft hooks;
    hooks.start = [](std::uint32_t prompt_rows) { return prompt_rows != 0U; };
    hooks.keep = [&](std::uint32_t, std::uint32_t keep) { kept += keep; };
    hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t, std::span<std::uint32_t> ids) {
        ++proposals;
        for (auto& id : ids) id = anchor = next_of(anchor);
        if (ids.size() > 2U && proposals % 3U == 0U) ids[2] = next_of(ids[2]);  // a rejected tail: rank 1 must rewind too
    };
    FakeTp b0, b1;
    const auto drafted = run(b0, b1, prompt, tokens, std::move(hooks), strix::ernie::dspark_declaration.id);
    check(drafted.ids == want, "drafted TP decode emits the plain greedy ids");
    check(proposals > 0U && kept == b0.rows.size(), "the drafter kept the prompt and all accepted verify rows");
    check(b0.rows == b1.rows, "drafted: both ranks hold the same rows");
    check(b0.passes == b1.passes && b0.rewinds == b1.rewinds && b0.rewinds > 0U,
          "drafted: rank 1 ran the same passes and rewinds as rank 0");
    check(b0.passes < a0.passes, "drafted: fewer TP passes than the plain rounds");
    check(drafted.follow.passes + 1U == b1.passes, "rank 1 replayed every verify pass of the leader");

    // A second request on the same devices: both reset, same result.
    const auto again = run(b0, b1, prompt, 20U, {}, "off");
    check(again.ids == std::vector<std::uint32_t>(want.begin(), want.begin() + 20), "second request after a reset");
    check(b0.resets == 2U && b1.resets == 2U && b0.rows == b1.rows, "second request: both ranks reset once more");
}

// The pair's host channel between two in-process ranks (the prompt frames of the served TP pair).
struct Pipe {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::byte> box[2];
    bool closed = false;
    struct End {
        Pipe* pipe;
        unsigned rank;
        void send(std::span<const std::byte> bytes) {
            std::lock_guard lock(pipe->m);
            pipe->box[1U - rank].insert(pipe->box[1U - rank].end(), bytes.begin(), bytes.end());
            pipe->cv.notify_all();
        }
        void receive(std::span<std::byte> bytes) {
            std::unique_lock lock(pipe->m);
            auto& mine = pipe->box[rank];
            pipe->cv.wait(lock, [&] { return pipe->closed || mine.size() >= bytes.size(); });
            if (mine.size() < bytes.size()) throw std::runtime_error("pipe closed");
            std::copy_n(mine.begin(), bytes.size(), bytes.begin());
            mine.erase(mine.begin(), mine.begin() + static_cast<std::ptrdiff_t>(bytes.size()));
        }
        void abort(const char*) {
            std::lock_guard lock(pipe->m);
            pipe->closed = true;
            pipe->cv.notify_all();
        }
    };
    End end(unsigned rank) { return {this, rank}; }
};

using ServedSlots = pr::TpServeSlots<FakeTp, Pipe::End>;

// The served TP pair: one resident lane behind the shared cohort on rank 0, tp_serve_follow on rank 1. Consecutive
// requests of one server run as native TP requests and emit the ids of plain greedy decode on both ranks' rows.
void served_pair(std::string_view mode, bool drafted) {
    constexpr std::uint32_t context = 4096U;
    const std::vector<std::vector<std::uint32_t>> prompts{{1U, 2U, 3U, 4U, 5U}, {7U, 0U, 6U}, {2U}};
    const std::array<std::uint32_t, 3> budgets{33U, 1U, 20U};
    Swap swap;
    Pipe pipe;
    FakeTp r0, r1;
    auto lead_host = pipe.end(0U), follow_host = pipe.end(1U);
    std::uint64_t followed = 0;
    std::exception_ptr failed;
    std::thread follower([&] {
        try {
            followed = pr::tp_serve_follow(r1, follow_host, swap.side(1U), context);
        } catch (...) {
            failed = std::current_exception();
        }
    });
    std::vector<std::vector<std::uint32_t>> got(prompts.size());
    std::vector<std::string> errors;
    std::uint32_t proposals = 0;
    try {
        pr::FollowerDraft hooks;
        if (drafted) {
            hooks.start = [](std::uint32_t rows) { return rows != 0U; };
            hooks.keep = [](std::uint32_t, std::uint32_t) {};
            hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t, std::span<std::uint32_t> ids) {
                ++proposals;
                for (auto& id : ids) id = anchor = next_of(anchor);
                if (ids.size() > 1U && proposals % 2U == 0U) ids[1] = next_of(ids[1]);  // a rejected tail on both ranks
            };
        }
        auto slots = std::make_unique<ServedSlots>(r0, lead_host, swap.side(0U), std::move(hooks), std::string(mode), context, false);
        auto* const resident = slots.get();
        check(resident->mode() == mode && !resident->final_logits_supported() &&
              std::string_view(ServedSlots::prefill_group_refusal()) == "ernie-tp-single-prompt-executor",
              "the served TP provider reports its mode, score policy and prompt executor");
        strix::serve::FixedKvCohort<ServedSlots> backend(std::move(slots), context, pr::kVerifyRows, 1U);
        backend.bind_lanes(std::make_unique<pr::PairDraft<ServedSlots>>(*resident, mode));
        strix::serve::CohortDecoder decoder(backend, pr::cohort_config(context, mode, drafted ? pr::kVerifyRows - 1U : 0U));
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            strix::serve::CohortRequest request;
            request.prompt = prompts[i];
            request.max_tokens = budgets[i];
            request.context_tokens = context - static_cast<std::uint32_t>(prompts[i].size());
            request.traits = {0U};  // the greedy ID policy of the served route
            request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
            request.publish = [&got, i](std::span<const std::uint32_t> t) {
                got[i].insert(got[i].end(), t.begin(), t.end());
                return true;
            };
            request.reuse = request.retain = false;
            decoder.submit(std::move(request));
        }
        decoder.run();
        for (const auto& result : decoder.take_finished())
            if (!result.error.empty()) errors.push_back(result.error);
        check(resident->requests() == prompts.size(), "every request was framed to rank 1 once");
    } catch (...) {
        lead_host.abort("test");
        follower.join();
        throw;
    }  // leaving the scope destroyed the provider, which sent the done header
    follower.join();
    if (failed) std::rethrow_exception(failed);
    check(errors.empty(), "served TP requests finish without an error" + (errors.empty() ? std::string() : ": " + errors.front()));
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        std::vector<std::uint32_t> want{next_of(prompts[i].back())};
        while (want.size() < budgets[i]) want.push_back(next_of(want.back()));
        check(got[i] == want, "served TP request " + std::to_string(i) + " emits the plain greedy ids");
    }
    check(followed == prompts.size(), "rank 1 followed every request and left on the done header");
    check(r0.rows == r1.rows && r0.passes == r1.passes && r0.rewinds == r1.rewinds,
          "served TP: both ranks hold the same rows after the same passes and rewinds");
    check(r0.resets == prompts.size() && r1.resets == prompts.size(), "each request starts from a reset pair");
    check(!drafted || (proposals > 0U && r0.rewinds > 0U), "the drafted served request verified and rejected proposals");
}

// The wide prefill piece plan: the row bound, its off value, and the attention pieces every plan keeps.
void prefill_piece_plan() {
    static_assert(pr::kTpPrefillRows == 1024U && pr::kTpPrefillRowsIncumbent == 128U && pr::kTpStepRows == 16U);
    static_assert(pr::kTpPrefillRows % pr::kAttentionPiece == 0U);
    // The widest join row of a layer: top-k latent rows plus one half of the shared GLU (10 x 2048 + 1024 values).
    constexpr std::size_t row_values = 10U * 2048U + 1024U;
    static_assert(pr::tp_prefill_wire_values(128U, row_values) == 2752512U);
    static_assert(pr::tp_prefill_wire_values(1024U, row_values) * sizeof(std::uint16_t) == 44040192U);  // one join message
    static_assert(pr::tp_prefill_wire_bytes(1024U, row_values) == 528482304U);  // join buffers of a rank
    static_assert(pr::tp_prefill_wire_bytes(128U, row_values) == 66060288U);
    for (const long long rows : {128LL, 256LL, 512LL, 1024LL})
        check(pr::tp_prefill_rows(rows) == static_cast<unsigned>(rows), "whole attention pieces up to 1024 are accepted");
    for (const long long rows : {0LL, 16LL, 127LL, 192LL, 1000LL, 1152LL, 2048LL, -128LL}) {
        bool refused = false;
        try { (void)pr::tp_prefill_rows(rows); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "STRIX_ERNIE_TP_PREFILL_ROWS=" + std::to_string(rows) + " is refused");
    }
    const auto plan = [](std::size_t prompt, unsigned cap, bool wide_prefill) {
        std::vector<unsigned> pieces;
        const bool wide = pr::tp_prefill_wide(prompt, wide_prefill);
        for (std::size_t at = 0; at < prompt;) {
            pieces.push_back(pr::tp_prefill_piece(prompt - at, wide ? cap : pr::kTpStepRows, wide));
            at += pieces.back();
        }
        return pieces;
    };
    using Pieces = std::vector<unsigned>;
    check(plan(63U, 1024U, true) == Pieces{16U, 16U, 16U, 15U} && plan(300U, 1024U, false).size() == 19U,
          "short prompts and the small schedule keep 16-row steps");
    check(plan(64U, 1024U, true) == Pieces{64U} && plan(127U, 1024U, true) == Pieces{127U} && plan(128U, 1024U, true) == Pieces{128U},
          "a prompt within one attention piece is one step at either bound");
    check(plan(136U, 1024U, true) == Pieces{128U, 8U} && plan(1024U, 1024U, true) == Pieces{1024U} &&
          plan(1100U, 1024U, true) == Pieces{1024U, 76U} && plan(2700U, 1024U, true) == Pieces{1024U, 1024U, 640U, 12U},
          "wide steps are whole attention pieces; the tail is one piece of its own");
    for (const std::size_t prompt : {64U, 100U, 128U, 136U, 777U, 1024U, 1100U, 2700U, 8191U}) {
        // 128 restores the incumbent sequence: min(128, remaining) at every step.
        Pieces incumbent;
        for (std::size_t at = 0; at < prompt; at += incumbent.back())
            incumbent.push_back(static_cast<unsigned>(std::min<std::size_t>(128U, prompt - at)));
        check(plan(prompt, 128U, true) == incumbent, "STRIX_ERNIE_TP_PREFILL_ROWS=128 restores the incumbent prompt steps");
        for (const unsigned cap : {256U, 512U, 1024U}) {
            std::size_t rows = 0;
            for (const auto piece : plan(prompt, cap, true)) {
                check(piece != 0U && piece <= cap && (piece % pr::kAttentionPiece == 0U || piece < pr::kAttentionPiece),
                      "every step is whole attention pieces or one short tail");
                rows += piece;
            }
            check(rows == prompt, "the steps cover the prompt once");
        }
    }
}

void served_pair_contract() {
    Swap swap;
    Pipe pipe;
    FakeTp device;
    auto host = pipe.end(0U);
    const auto refuses = [](auto&& step) {
        try {
            step();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    {
        ServedSlots slots(device, host, swap.side(0U), {}, "off", 16U, false);
        const std::vector<std::uint32_t> prompt{1U, 2U};
        slots.allocate_slots(1U);
        check(refuses([&] { slots.allocate_slots(2U); }), "the tensor pair serves one lane");
        check(refuses([&] { (void)slots.prefill_slot_first(1U, prompt, true); }), "lane 1 is refused");
        check(refuses([&] { slots.bind_slot(0U, 0U, std::array{2U}); }) && refuses([&] { slots.bind_slot(0U, 0U, std::array{3U}); }),
              "score rows need the whole head; an unknown score policy is refused");
        slots.bind_slot(0U, 0U, std::array{0U});
        check(refuses([&] { (void)slots.prefill_slot_first(0U, std::vector<std::uint32_t>(16U, 1U), true); }) &&
              refuses([&] { (void)slots.prefill_slot_first(0U, {}, true); }), "a prompt outside the context is refused");
        check(slots.max_slot_window() == pr::kVerifyRows && !slots.model_ready(0U) && slots.requests() == 0U &&
              pipe.box[1].empty(), "refused calls frame nothing to rank 1");
        slots.release_slot(0U);  // nothing open: no message
        check(pipe.box[1].empty(), "releasing an idle lane sends nothing");
        check(slots.healthy(), "refused arguments leave the pair healthy");
    }
    check(pipe.box[1].size() == sizeof(pr::RequestHeader), "shutdown sends exactly the done header");
    {
        struct BrokenTp : FakeTp {
            std::uint32_t step(std::span<const std::uint32_t>, unsigned) {
                throw std::runtime_error("injected TP device failure");
            }
        } broken_device;
        Pipe broken;
        auto broken_host = broken.end(0U);
        pr::TpServeSlots<BrokenTp, Pipe::End> slots(broken_device, broken_host, {}, {}, "off", 16U, false);
        slots.bind_slot(0U, 0U, std::array{0U});
        check(slots.healthy() && refuses([&] { (void)slots.prefill_slot_first(0U, std::array{1U, 2U}, true); }) &&
                  !slots.healthy(), "a TP device exception permanently clears readiness");
        const auto framed = broken.box[1].size();
        check(refuses([&] { (void)slots.prefill_slot_first(0U, std::array{1U, 2U}, true); }) &&
                  !slots.healthy() && broken.box[1].size() == framed,
              "a failed TP pair refuses later prompts without framing more work");
    }
    {
        // Readiness: an aborted pair is unhealthy for good, refuses the next prompt and frames nothing at shutdown.
        Pipe broken;
        auto broken_host = broken.end(0U);
        {
            ServedSlots slots(device, broken_host, swap.side(0U), {}, "off", 16U, false);
            const std::vector<std::uint32_t> prompt{1U, 2U};
            check(slots.healthy(), "a fresh pair is healthy");
            slots.abort();
            slots.abort();
            check(!slots.healthy() && refuses([&] { (void)slots.prefill_slot_first(0U, prompt, true); }) && !slots.healthy(),
                  "an aborted pair reports unhealthy and refuses the next prompt");
        }
        check(broken.box[1].empty(), "a failed pair sends no done header");
    }
    Pipe::End follow = pipe.end(1U);
    std::vector<std::uint32_t> prompt;
    unsigned budget = 0;
    check(!pr::receive_tp_prompt(follow, 0U, 16U, prompt, budget), "rank 1 reads the done header and leaves");
}
}  // namespace

int main() {
    try {
        checkpoint_consumer_coverage();
        draft_after_prefill(56U);
        draft_after_prefill(2048U);
        drafted_equals_plain();
        served_pair("off", false);
        served_pair(strix::ernie::dspark_declaration.id, true);
        served_pair_contract();
        prefill_piece_plan();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_tp_speculation_tests PASS\n";
    return 0;
}

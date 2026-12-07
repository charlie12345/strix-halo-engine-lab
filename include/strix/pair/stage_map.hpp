#pragma once
// A StageMap cuts the layers into world*v stages, with stage s on rank s % world. StagePipes runs one two-slot
// Pipe per directed link, from the owner of stage s to the owner of stage s + 1. Each pipe needs its own ordered
// duplex stream for frames and ACKs. Frame and execution order come from regime.hpp.
// Wire v4 adds [43] boundary and [44] StageMap FNV-1a. A two-rank map with one stage per rank uses wire v3.
#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "strix/pair/pipe.hpp"
#include "strix/pair/regime.hpp"

namespace strix::pair {
struct StageMap {
    std::vector<StageCut> cuts;     // world*v + 1 entries, front 0, back = layers (half cuts allowed inside)
    unsigned world = 2U;
    std::uint32_t stages() const noexcept { return cuts.empty() ? 0U : static_cast<std::uint32_t>(cuts.size() - 1U); }
    std::uint32_t virtual_stages() const noexcept { return world == 0U ? 0U : stages() / world; }
    std::uint32_t layers() const noexcept { return cuts.empty() ? 0U : cuts.back().layer; }
    unsigned owner(std::uint32_t stage) const noexcept { return stage % world; }
    std::uint64_t wire_version() const noexcept { return stages() == 2U ? 3U : 4U; }
    // Stage that owns the sequence state of `layer` (a half cut leaves the cut layer's state with the earlier stage).
    std::uint32_t stage_of(std::uint32_t layer) const {
        for (std::uint32_t s = 0; s < stages(); ++s)
            if (layer < cuts[s + 1U].state_begin()) return s;
        throw std::out_of_range("pair stage map: layer outside the model");
    }
    bool owns(unsigned rank, std::uint32_t layer) const { return owner(stage_of(layer)) == rank; }
    // Contiguous [begin, end) layer runs whose sequence state `rank` owns, in layer order (one run per owned stage
    // when the stages of a rank are not adjacent): what a rank hands off after a layer-pipelined prefill.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> state_runs(unsigned rank) const {
        std::vector<std::pair<std::uint32_t, std::uint32_t>> runs;
        for (std::uint32_t layer = 0; layer < layers(); ++layer) {
            if (!owns(rank, layer)) continue;
            if (!runs.empty() && runs.back().second == layer) ++runs.back().second;
            else runs.emplace_back(layer, layer + 1U);
        }
        return runs;
    }
    std::string text() const {
        std::string out;
        for (const auto& cut : cuts) out += (out.empty() ? "" : ",") + cut.text();
        return out;
    }
    std::uint64_t fnv() const noexcept {
        std::uint64_t hash = 1469598103934665603ULL;
        for (const char ch : text()) hash = (hash ^ static_cast<unsigned char>(ch)) * 1099511628211ULL;
        if (world != 2U)
            for (unsigned byte = 0; byte < 4U; ++byte)
                hash = (hash ^ ((world >> (8U * byte)) & 0xffU)) * 1099511628211ULL;
        return hash;
    }
    static StageMap parse(std::string_view text, std::uint32_t layers, unsigned world = 2U) {
        StageMap map;
        map.world = world;
        while (!text.empty()) {
            const auto comma = text.find(',');
            map.cuts.push_back(StageCut::parse(text.substr(0, comma)));
            text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1U);
        }
        map.validate(layers);
        return map;
    }
    static StageMap single(StageCut cut, std::uint32_t layers) {   // v = 1, today's [0,cut) | [cut,L)
        StageMap map{{StageCut(0U), cut, StageCut(layers)}};
        map.validate(layers);
        return map;
    }
    void validate(std::uint32_t layers) const {
        if (world < 2U || stages() < world || stages() % world != 0U)
            throw std::invalid_argument("pair stage map needs world*v + 1 cuts");
        if (cuts.front() != StageCut(0U) || cuts.back() != StageCut(layers)) throw std::invalid_argument("pair stage map must span 0..layers");
        for (std::size_t i = 1; i < cuts.size(); ++i)
            if (cuts[i].units() <= cuts[i - 1U].units()) throw std::invalid_argument("pair stage map cuts must ascend");
    }
};

// Whole-layer cuts minimising the slowest of the world*v stages (`tail_ms` lands on the last one, e.g. the head);
// `legal(layer)` is the engine's cut rule. Ties keep the earliest cuts.
inline StageMap balance_map(std::span<const double> layer_ms, double tail_ms, std::uint32_t v,
    const std::function<bool(std::uint32_t)>& legal, unsigned world = 2U) {
    const auto layers = static_cast<std::uint32_t>(layer_ms.size());
    if (world < 2U || v == 0U || v > layers / world)
        throw std::invalid_argument("pair stage map: invalid world or more stages than layers");
    const std::uint32_t stages = world * v;
    std::vector<double> prefix(layers + 1U, 0.0);
    for (std::uint32_t l = 0; l < layers; ++l) prefix[l + 1U] = prefix[l] + layer_ms[l];
    const auto stage_ms = [&](std::uint32_t a, std::uint32_t b) { return prefix[b] - prefix[a] + (b == layers ? tail_ms : 0.0); };
    constexpr double inf = std::numeric_limits<double>::infinity();
    // best[k][e]: slowest stage of the first k stages ending at layer e; from[k][e]: start of stage k - 1.
    std::vector<std::vector<double>> best(stages + 1U, std::vector<double>(layers + 1U, inf));
    std::vector<std::vector<std::uint32_t>> from(stages + 1U, std::vector<std::uint32_t>(layers + 1U, 0U));
    best[0][0] = 0.0;
    for (std::uint32_t k = 1; k <= stages; ++k)
        for (std::uint32_t e = k; e <= layers; ++e) {
            if (e != layers && (k == stages || !legal(e))) continue;
            for (std::uint32_t a = k - 1U; a < e; ++a) {
                if (best[k - 1U][a] == inf) continue;
                const double worst = std::max(best[k - 1U][a], stage_ms(a, e));
                if (worst < best[k][e]) { best[k][e] = worst; from[k][e] = a; }
            }
        }
    if (best[stages][layers] == inf) throw std::invalid_argument("pair stage map: no legal cuts");
    StageMap map;
    map.world = world;
    map.cuts.assign(stages + 1U, StageCut(0U));
    for (std::uint32_t k = stages, e = layers; k > 0U; e = from[k][e], --k) map.cuts[k] = StageCut(e);
    map.validate(layers);
    return map;
}

// Exactly v stages per rank over uniform layer costs (balance_map: whole-layer cuts, ties keep the earliest cuts).
// An explicit v (identity emulation, a named virtual-stage count) uses this; v = 0 or more stages than layers is refused.
[[nodiscard]] inline StageMap uniform_stage_map(std::uint32_t layers, std::uint32_t v, unsigned world = 2U) {
    const std::vector<double> uniform(layers, 1.0);
    return balance_map(uniform, 0.0, v, [](std::uint32_t) { return true; }, world);
}

// Default stage map when the deployment names none: v stages per rank, with whole-layer cuts from balance_map over
// uniform layer costs. Fill and drain cost one stage, with world*(v-1) extra seam hops per window. Measured on two
// ranks (Hy4 42 layers, 2048-row
// windows, bitwise equal to v = 1): v = 3 beats v = 1 by 13-17 % at 4 windows (8K) and 4 % at 16 (32K). One window has
// nothing to overlap: v = 1. v is lowered until every stage holds at least `min_layers` layers.
// `max_windows` (0: no limit) bounds where interleaving pays: it saves about one window of fill/drain per prompt but
// moves 2v-1 seams per window instead of one, so past some window count the extra link time wins. Measured Qwen4 UD
// (k-pf2run, two Strix over usb4, 2048-row windows): v=3 -11 % EXACT / -5 % TURBO at 4 windows, +5 % TURBO / tie
// EXACT at 16.
[[nodiscard]] inline StageMap default_stage_map(std::uint32_t layers, std::uint64_t windows, std::uint32_t v = 3U,
                                                std::uint32_t min_layers = 4U, unsigned world = 2U,
                                                std::uint64_t max_windows = 0U) {
    if (world < 2U || layers < world) throw std::invalid_argument("pair stage map: a layer pipeline needs at least one layer per rank");
    if (windows < 2U || (max_windows != 0U && windows > max_windows)) v = 1U;
    v = std::min(v, layers / world / std::max(min_layers, 1U));
    return uniform_stage_map(layers, std::max(v, 1U), world);
}

// Measured pipeline cost as a function of the prompt length n: one window of u rows costs
// fixed_ms + (ms_per_row + ms_per_row_per_position x n) x u over all stages (attention grows with context),
// and every stage boundary sends one frame of hop_latency_ms + hop_ms_per_row x u (copies out and in, fence, link), on
// one link per direction or, with `one_link`, one shared link (regime.hpp interleaved_wall_ms).
// Engines declare it as data from their receipts; `at(n)` is the regime.hpp cost of that prompt.
// The one-node alternative (single_ms_per_row + single_ms_per_row_per_position x n per prompt row, the same pack on one
// node from its own receipt) makes the 1-vs-N choice a verified comparison: the pipeline is planned only when it beats
// that wall (by a declared measured min_gain, default 0). Without it (0) the plan still pipelines but reports the choice as unproven.
struct LayerPipeCost {
    double fixed_ms = 0.0;
    double ms_per_row = 0.0;
    double ms_per_row_per_position = 0.0;
    double hop_latency_ms = 0.0;
    double hop_ms_per_row = 0.0;
    bool one_link = false;
    double single_ms_per_row = 0.0;
    double single_ms_per_row_per_position = 0.0;
    double min_gain = 0.0;   // declared measured margin only; default 0 (no gain bar)
    [[nodiscard]] PipelineCost at(std::uint64_t rows) const {
        PipelineCost cost;
        cost.fixed_ms = fixed_ms;
        cost.ms_per_row = ms_per_row + ms_per_row_per_position * static_cast<double>(rows);
        cost.hop_latency_ms = hop_latency_ms;
        cost.hop_ms_per_row = hop_ms_per_row;
        cost.one_link = one_link;
        cost.single_ms_per_row = single_ms_per_row + single_ms_per_row_per_position * static_cast<double>(rows);
        cost.min_gain = min_gain;
        return cost;
    }
};
struct StagePlan {
    PipelineChoice choice;  // chunk = rows per window (0: no window shorter than the prompt), virtual_stages = v
    StageMap map;           // world*v stages (one stage per rank when v = 1)
};
// Rows per window AND stages per rank of a layer pipeline from the prompt length, the per-layer cost and the
// link cost, instead of fixed constants: the shared event model (regime.hpp interleaved_wall_ms through
// choose_pipeline) over `chunks` x `virtual_stages`; v is legal when every one of the world*v stages keeps at least
// `min_layers` whole layers. The map is balance_map over `layer_ms` (uniform when empty). Scheduling only: every layer
// sees the same windows in prompt order, so the bits follow the window width alone (an engine whose width changes no
// bit may hand any width; otherwise it passes its one legal width). No window shorter than the prompt: chunk 0, v = 1.
// The choice is the layout-aware rule against the declared one-node wall (and `layout`: a tensor_split pack whose whole
// stage layers do not fit next to its decode layout stays on its tensor route): when the pipeline does not win, the plan
// is the no-window shape (chunk 0, v = 1) and choice.mode / choice.reason say why, for the caller to route one node.
template <class Legal>
[[nodiscard]] StagePlan plan_stages(std::uint64_t rows, std::uint32_t layers, const LayerPipeCost& cost,
    std::span<const std::uint32_t> chunks, Legal&& legal, std::span<const std::uint32_t> virtual_stages,
    std::span<const double> layer_ms = {}, std::uint32_t min_layers = 4U, const LayoutDecl& layout = {}, unsigned world = 2U) {
    if (world < 2U || layers < world) throw std::invalid_argument("pair stage plan: a layer pipeline needs at least one layer per rank");
    if (!layer_ms.empty() && layer_ms.size() != layers) throw std::invalid_argument("pair stage plan: one cost per layer");
    const auto legal_v = [&](std::uint32_t v) { return v >= 1U && v <= layers / world / std::max(min_layers, 1U); };
    StagePlan plan;
    plan.choice = choose_pipeline(rows, cost.at(rows), chunks, std::forward<Legal>(legal), virtual_stages, legal_v, layout, world);
    if (plan.choice.mode != Mode::pipeline) plan.choice.chunk = 0U;
    else if (cost.single_ms_per_row <= 0.0) plan.choice.reason += " (one-node cost undeclared: unproven)";
    const std::uint32_t v = plan.choice.chunk == 0U ? 1U : plan.choice.virtual_stages;
    plan.choice.virtual_stages = v;
    const std::vector<double> uniform(layer_ms.empty() ? layers : 0U, 1.0);
    plan.map = balance_map(layer_ms.empty() ? std::span<const double>(uniform) : layer_ms, 0.0, v,
        [](std::uint32_t) { return true; }, world);
    return plan;
}

// One direction of the pair link: ordered send/receive of that direction's frames and their ACKs.
struct PipeLink {
    Pipe::Send send;
    Pipe::Receive receive;
    std::function<void()> abort;
    Pipe::TransferPiece transfer_piece = {};
};
struct StagePipeLinks {
    PipeLink outgoing;  // this rank -> next rank, when the map has that boundary
    PipeLink incoming;  // previous rank -> this rank, when the map has that boundary
};
struct StageStep { std::uint32_t stage = 0; std::uint64_t chunk = 0; };

class StagePipes {
public:
    // `forward` carries even boundaries (rank 0 sends), `reverse` odd ones (rank 1 sends). At v = 1 the reverse
    // link is never used. options.validate is the engine's validator; StagePipes checks [42]-[44] first.
    StagePipes(unsigned rank, StageMap map, std::uint64_t chunks, PipeLink forward, PipeLink reverse, PipeOptions options,
        std::function<std::shared_ptr<PipeStaging>()> staging = {}, Pipe::Checksum checksum = {})
        : StagePipes(rank, pair_map(std::move(map)), chunks,
            rank == 0U ? StagePipeLinks{std::move(forward), std::move(reverse)}
                       : StagePipeLinks{std::move(reverse), std::move(forward)},
            std::move(options), std::move(staging), std::move(checksum)) {}

    StagePipes(unsigned rank, StageMap map, std::uint64_t chunks, StagePipeLinks links, PipeOptions options,
        std::function<std::shared_ptr<PipeStaging>()> staging = {}, Pipe::Checksum checksum = {})
        : rank_(rank), map_(std::move(map)), chunks_(chunks) {
        map_.validate(map_.layers());
        if (rank_ >= map_.world || !valid_stage_shape(chunks_, map_.virtual_stages(), stage_group_chunks, map_.world))
            throw std::invalid_argument("pair stage pipes: invalid rank or oversized stage shape");
        const unsigned in_dir = incoming_rank();
        const auto check_link = [&](unsigned producer, const PipeLink& link) {
            if (count(producer) != 0U && (!link.send || !link.receive || !link.abort))
                throw std::invalid_argument("pair stage pipes: missing directed link");
        };
        check_link(rank_, links.outgoing);
        check_link(in_dir, links.incoming);
        const std::uint32_t stages = map_.stages();
        for (std::uint64_t base = 0; base < chunks_; base += stage_group_chunks)
            for (std::uint32_t s = rank_; s < stages; s += map_.world)
                for (std::uint64_t c = base; c < std::min<std::uint64_t>(chunks_, base + stage_group_chunks); ++c)
                    order_.push_back({s, c});
        options.wire_version = wire_version();
        auto& out_link = links.outgoing;
        auto& in_link = links.incoming;
        if (count(rank_) != 0U)
            out_ = std::make_unique<Pipe>(0U, count(rank_), out_link.send, out_link.receive, out_link.abort, options, staging,
                checksum, out_link.transfer_piece);
        if (count(in_dir) != 0U) {
            auto in_options = options;
            in_options.validate = [this, engine = options.validate, in_dir](const PipeHeader& header, std::uint64_t sequence) {
                if (header[42] != wire_version()) throw std::runtime_error("pair stage seam wire version mismatch");
                if (wire_version() == 4U) {
                    // Recover the boundary in the producer's group -> round -> chunk order.
                    const auto rounds = stage_link_rounds(in_dir, map_.virtual_stages(), map_.world);
                    const auto base = sequence / (stage_group_chunks * rounds) * stage_group_chunks;
                    const auto size = std::min<std::uint64_t>(stage_group_chunks, chunks_ - base);
                    const auto round = (sequence - base * rounds) / size;
                    if (header[43] != round * map_.world + in_dir || header[44] != fnv_)
                        throw std::runtime_error("pair stage seam boundary or stage map mismatch");
                }
                return engine(header, sequence);
            };
            in_ = std::make_unique<Pipe>(1U, count(in_dir), in_link.send, in_link.receive, in_link.abort, std::move(in_options),
                staging, checksum, in_link.transfer_piece);
        }
    }
    // Receive workers capture this wrapper; its address must stay stable until they stop.
    StagePipes(StagePipes&&) = delete;
    StagePipes& operator=(StagePipes&&) = delete;

    const StageMap& map() const noexcept { return map_; }
    unsigned rank() const noexcept { return rank_; }
    std::uint64_t chunks() const noexcept { return chunks_; }
    std::uint64_t wire_version() const noexcept { return map_.wire_version(); }
    // This rank's execution order: (stage, chunk), groups of stage_group_chunks, depth-first inside a group.
    const std::vector<StageStep>& order() const noexcept { return order_; }
    std::uint64_t count(unsigned producer) const noexcept {
        return producer < map_.world ? chunks_ * stage_link_rounds(producer, map_.virtual_stages(), map_.world) : 0U;
    }
    std::uint64_t sequence(std::uint64_t chunk, std::uint32_t boundary) const {
        if (chunk >= chunks_ || boundary >= map_.stages() - 1U) throw std::out_of_range("pair stage seam: no such boundary");
        return stage_sequence(chunk, boundary, chunks_, map_.virtual_stages(), stage_group_chunks, map_.world);
    }
    // Producer (owner of stage `boundary`): the pipe-owned words are set; the engine adds its own and releases.
    // A step releases its input before it acquires its output (load, fence, release_in, then compute and save). With
    // two slots per direction, holding the input while waiting for an output slot is a circular wait at v > 1:
    // the output slot frees only when the peer consumes, and the peer can be waiting for this rank's ACK of the held
    // input. That is what deadlocked Qwen4 v=3 over usb4 (k-tkc4 t1r). regime.hpp interleaved_wall_ms prices the
    // release-at-load form.
    // The mirror case is refused too: a held output frame is not on the wire yet, so waiting for an input with it
    // held can wait for a peer that waits for that very frame. Both checks throw std::logic_error instead of hanging.
    PipeFrame& acquire_out(std::uint64_t chunk, std::uint32_t boundary) {
        if (held_in_)
            throw std::logic_error("pair stage seam: release the step's input frame before acquiring its output "
                                   "(hold-and-wait deadlocks interleaved stages)");
        if (held_out_) throw std::logic_error("pair stage seam: one output frame at a time (release the previous one first)");
        const auto q = checked(chunk, boundary, rank_, next_out_);
        auto& frame = out_->acquire(q);
        held_out_ = true;
        frame.header[1] = q;
        frame.header[41] = count(rank_);
        if (wire_version() == 4U) { frame.header[43] = boundary; frame.header[44] = fnv_; }
        return frame;
    }
    void release_out(std::uint64_t chunk, std::uint32_t boundary) {
        out_->release(advance(chunk, boundary, rank_, next_out_));
        held_out_ = false;
    }
    // Consumer (owner of stage boundary + 1): the only way to read a seam is a scoped InFrame. The engine loads the
    // rows, fences, then calls release() (or leaves the scope), so no adapter can carry an input frame into the
    // step's compute or its output acquire. Leaving the scope by an exception does not acknowledge the frame (it was
    // not consumed); the pipes stay poisoned and every later frame call throws instead of waiting.
    class InFrame {
    public:
        InFrame(InFrame&& other) noexcept
            : pipes_(std::exchange(other.pipes_, nullptr)), frame_(other.frame_), sequence_(other.sequence_),
              unwinding_(other.unwinding_) {}
        InFrame(const InFrame&) = delete;
        InFrame& operator=(const InFrame&) = delete;
        InFrame& operator=(InFrame&&) = delete;
        ~InFrame() {
            if (!pipes_) return;
            if (std::uncaught_exceptions() > unwinding_) {  // not consumed: no ACK; the slot stays busy, refuse from now on
                pipes_->poisoned_ = true;
                pipes_->held_in_ = false;
            } else pipes_->release_in(sequence_);
        }
        PipeFrame& frame() const {
            if (!pipes_) throw std::logic_error("pair stage seam: input frame used after its release");
            return *frame_;
        }
        // Call right after the engine's load fence: the slot goes back to the peer (ACK) now.
        void release() {
            if (!pipes_) throw std::logic_error("pair stage seam: input frame released twice");
            std::exchange(pipes_, nullptr)->release_in(sequence_);
        }
        bool held() const noexcept { return pipes_ != nullptr; }
    private:
        friend class StagePipes;
        InFrame(StagePipes& owner, PipeFrame& slot, std::uint64_t q) noexcept
            : pipes_(&owner), frame_(&slot), sequence_(q), unwinding_(std::uncaught_exceptions()) {}
        StagePipes* pipes_;
        PipeFrame* frame_;
        std::uint64_t sequence_;
        int unwinding_;
    };
    [[nodiscard]] InFrame load_in(std::uint64_t chunk, std::uint32_t boundary) {
        if (held_in_) throw std::logic_error("pair stage seam: one input frame at a time (release the previous one first)");
        if (held_out_)
            throw std::logic_error("pair stage seam: release the output frame before waiting for an input "
                                   "(hold-and-wait deadlocks interleaved stages)");
        const auto q = checked(chunk, boundary, incoming_rank(), next_in_);
        auto& frame = in_->acquire(q);
        held_in_ = true;
        return InFrame(*this, frame, q);
    }
    bool holds_input() const noexcept { return held_in_; }
    bool holds_output() const noexcept { return held_out_; }
    // Every frame of both directions was consumed (both transports may then carry the hand-off).
    void finish() {
        if (poisoned_) throw std::logic_error("pair stage seam: an input frame was abandoned by an exception");
        if (held_in_ || held_out_) throw std::logic_error("pair stage seam: finish with a frame still held");
        if (out_) out_->finish(count(rank_));
        if (in_) in_->finish(count(incoming_rank()));
    }
private:
    static StageMap pair_map(StageMap map) {
        if (map.world != 2U) throw std::invalid_argument("pair stage pipes: two-direction constructor requires world 2");
        return map;
    }
    unsigned incoming_rank() const noexcept { return rank_ == 0U ? map_.world - 1U : rank_ - 1U; }
    // Only InFrame releases an input: the sequence was checked against the shared order when it was acquired.
    void release_in(std::uint64_t q) {
        in_->release(q);
        ++next_in_;
        held_in_ = false;
    }
    std::uint64_t checked(std::uint64_t chunk, std::uint32_t boundary, unsigned producer, std::uint64_t next) const {
        if (poisoned_) throw std::logic_error("pair stage seam: an input frame was abandoned by an exception");
        if (map_.owner(boundary) != producer) throw std::logic_error("pair stage seam: boundary of the other direction");
        const auto q = sequence(chunk, boundary);
        if (q != next) throw std::logic_error("pair stage seam: frame out of the shared stage order");
        return q;
    }
    std::uint64_t advance(std::uint64_t chunk, std::uint32_t boundary, unsigned producer, std::uint64_t& next) {
        const auto q = checked(chunk, boundary, producer, next);
        ++next;
        return q;
    }
    unsigned rank_;
    StageMap map_;
    std::uint64_t chunks_;
    std::uint64_t fnv_ = map_.fnv();
    std::vector<StageStep> order_;
    std::uint64_t next_out_ = 0, next_in_ = 0;
    bool held_in_ = false;   // an acquired input frame not released yet (acquire_out refuses while set)
    bool held_out_ = false;  // an acquired output frame not released yet (load_in refuses while set)
    bool poisoned_ = false;  // an InFrame left its scope by an exception (its slot stays busy: refuse, never wait)
    std::unique_ptr<Pipe> out_, in_;  // declared last: destroyed (workers stopped) before the state above
};
} // namespace strix::pair

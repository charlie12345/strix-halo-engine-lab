#pragma once
// Resident pair forms for described models: the two explicit ways a pair keeps one session's state split between two
// ranks after the prefill, next to the incumbents that keep it whole.
//   single            incumbent: one node holds the whole model and the whole state.
//   replica           incumbent: two independent whole-model replicas (C4 HTTP: requests are spread, nothing crosses).
//   tp2-resident      explicit: both ranks keep the model and the session for its whole life; every decode step joins
//                     the row partials of each layer over the link. The joins re-associate the expert and head sums,
//                     so EXACT refuses it (the EXACT expert order and accumulator are not reassigned); FAST/TURBO only.
//   layer-pair-serve  explicit: the layer-pair prefill keeps its layer ownership through decode and HTTP; each step
//                     sends one seam row forward and one token id back. Every layer runs whole on its owner, so the
//                     arithmetic is the one-node arithmetic and EXACT may use it.
// Admission is shared: memory through the layer-pair provider (strix/deploy/layer_pair.hpp: tp2 / pipeline
// footprints), cost through the declared or measured link rate against the one-node step. `auto` never picks a
// resident form: it keeps single (one node) or replica (two nodes). The command line and the server parse their
// fields through one function (apply_field), so the same values give the same route digest.
// Both ranks agree on open, return and reopen with the deployment's symmetric Exchange.
// The layer-pair request loop accepts one-way step and cancellation frames from rank 0.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "strix/deploy/binding.hpp"
#include "strix/deploy/layer_pair.hpp"

namespace strix::deploy::resident {

enum class Form : std::uint32_t { automatic = 0, single = 1, replica = 2, tp2_resident = 3, layer_pair_serve = 4 };

[[nodiscard]] constexpr std::string_view name(Form f) {
    switch (f) {
    case Form::automatic: return "auto";
    case Form::single: return "single";
    case Form::replica: return "replica";
    case Form::tp2_resident: return "tp2-resident";
    case Form::layer_pair_serve: return "layer-pair-serve";
    }
    return "auto";
}
[[nodiscard]] inline Form parse_form(std::string_view text) {
    for (const auto f : {Form::automatic, Form::single, Form::replica, Form::tp2_resident, Form::layer_pair_serve})
        if (text == name(f)) return f;
    if (text == "replicas") return Form::replica;
    throw std::invalid_argument("pair form must be auto|single|replica|tp2-resident|layer-pair-serve, got " + std::string(text));
}
[[nodiscard]] constexpr bool split_state(Form f) { return f == Form::tp2_resident || f == Form::layer_pair_serve; }

// One request, whatever its entry point.
struct Request {
    Form form = Form::automatic;
    std::string profile = "exact";  // exact | fast | turbo
    std::uint32_t context = 8192, slots = 1;
    std::string link = "usb4auto";
};

// The one field parser of the command line and the server: "--pair-form" / "pair_form" are the same key.
inline void apply_field(Request& r, std::string_view key, std::string_view value) {
    std::string k(key);
    while (!k.empty() && k.front() == '-') k.erase(k.begin());
    std::replace(k.begin(), k.end(), '_', '-');
    const auto number = [&]() -> std::uint32_t {
        if (value.empty() || value.size() > 9 || !std::all_of(value.begin(), value.end(), [](char c) { return c >= '0' && c <= '9'; }))
            throw std::invalid_argument("pair field " + k + " needs a positive integer");
        const auto n = static_cast<std::uint32_t>(std::stoul(std::string(value)));
        if (!n) throw std::invalid_argument("pair field " + k + " needs a positive integer");
        return n;
    };
    if (k == "pair-form") r.form = parse_form(value);
    else if (k == "profile") {
        if (value != "exact" && value != "fast" && value != "turbo") throw std::invalid_argument("profile must be exact|fast|turbo");
        r.profile = std::string(value);
    } else if (k == "context") r.context = number();
    else if (k == "slots") r.slots = number();
    else if (k == "link") r.link = std::string(value);
    else throw std::invalid_argument("unknown pair field " + k);
}
// Command line: "--key value" pairs. Server: decoded JSON fields as key/value pairs.
[[nodiscard]] inline Request from_cli(const std::vector<std::string>& args) {
    Request r;
    if (args.size() % 2) throw std::invalid_argument("pair options come as --key value");
    for (std::size_t i = 0; i < args.size(); i += 2) {
        if (!args[i].starts_with("--")) throw std::invalid_argument("pair option " + args[i] + " must start with --");
        apply_field(r, args[i], args[i + 1]);
    }
    return r;
}
[[nodiscard]] inline Request from_fields(const std::vector<std::pair<std::string, std::string>>& fields) {
    Request r;
    for (const auto& [k, v] : fields) apply_field(r, k, v);
    return r;
}

// What one decode step costs on the link, and the one-node step it competes with.
struct Costs {
    double link_bytes_per_s = 0.0;  // declared or measured pair rate; 0 = unprofiled (resident forms refuse)
    double single_step_us = 0.0;    // one-node decode step at this context and width; 0 = no bound
};

struct Admission {
    Form form = Form::automatic;
    bool admitted = false;
    std::string reason;                  // why it was admitted or refused (logged on both entry points)
    Plan plan;                           // memory plan of the resident form (empty for incumbents)
    std::uint64_t step_link_bytes = 0;   // bytes crossing per decode step (both directions)
    double step_link_us = 0.0;
    std::uint32_t cut = 0, layers = 0;
    std::string digest;                  // route identity both ranks and both entry points must agree on
};

inline constexpr std::size_t kControlFrameBytes = 4U + 4U + 16U + 8U;

// Bytes one decode step moves over the link. tp2: two row joins per layer and slot (attention/recurrence, then the
// expert block). layer-pair-serve: one coordinator frame, one seam row forward and one 8-byte token id back per slot.
[[nodiscard]] inline std::uint64_t step_link_bytes(Form f, const LayerInventory& inv, std::uint32_t slots) {
    if (f == Form::tp2_resident) return checked_mul(checked_mul(2ULL * inv.layers(), inv.tp_gather_bytes / 2U), slots);
    if (f == Form::layer_pair_serve)
        return checked_mul(checked_add(inv.decode_seam_row_bytes ? inv.decode_seam_row_bytes : inv.seam_row_bytes,
                                       kControlFrameBytes + 8U), slots);
    return 0;
}

[[nodiscard]] inline std::string route_digest(const Request& r, const Admission& a, std::string_view model) {
    // A route identifies the agreed execution geometry. The deployment plan
    // separately records the observed free bytes, which vary across launches.
    const std::string canonical = std::string(model) + "|" + (a.admitted ? "admitted|" : "refused|") + std::string(name(a.form)) + "|" + r.profile + "|" +
        std::to_string(r.context) + "|" + std::to_string(r.slots) + "|" + r.link + "|" + std::to_string(a.cut) + "|" +
        std::to_string(a.layers) + "|" + std::to_string(a.step_link_bytes) + "|" +
        (a.plan.refused ? std::string("-") : a.plan.chosen.topology + "|" + a.plan.chosen.format.decode + "|" + a.plan.chosen.format.prefill);
    std::uint64_t h = 1469598103934665603ULL;
    for (const unsigned char c : canonical) { h ^= c; h *= 1099511628211ULL; }
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i, h >>= 4) out[static_cast<std::size_t>(i)] = hex[h & 15U];
    return out;
}

// Admission of one request on the measured devices. `inv.topologies` lists the executors the binary links.
[[nodiscard]] inline Admission admit(const Request& r, const std::vector<DeviceFacts>& devices, LayerInventory inv,
                                     const Costs& costs) {
    Admission a;
    a.layers = inv.layers();
    a.cut = inv.layers() >= 2 ? inv.pipeline_cut() : 0;
    a.form = r.form;
    const auto finish = [&](bool ok, std::string why) {
        a.admitted = ok;
        a.reason = std::move(why);
        a.digest = route_digest(r, a, inv.model);
        return a;
    };
    if (r.form == Form::automatic) {
        a.form = devices.size() >= 2 ? Form::replica : Form::single;
        return finish(true, "auto keeps the incumbent " + std::string(name(a.form)) + "; resident forms are explicit only");
    }
    if (r.form == Form::single || r.form == Form::replica) {
        if (r.form == Form::replica && devices.size() < 2) return finish(false, "replica needs two nodes");
        return finish(true, "incumbent " + std::string(name(r.form)) + " requested");
    }
    if (r.form == Form::tp2_resident && r.profile != "fast" && r.profile != "turbo")
        return finish(false, "tp2-resident joins expert and head partials across ranks (accumulation order changes); "
                             "FAST or TURBO required for TP2; EXACT admits layer-pair-serve");
    const auto topology = r.form == Form::tp2_resident ? std::string("tp2") : std::string("pipeline");
    if (std::find(inv.topologies.begin(), inv.topologies.end(), topology) == inv.topologies.end())
        return finish(false, std::string(name(r.form)) + " has no " + topology + " executor in this binary");
    if (devices.size() != 2) return finish(false, std::string(name(r.form)) + " needs exactly two measured nodes");
    if (!std::isfinite(costs.link_bytes_per_s) || costs.link_bytes_per_s <= 0.0)
        return finish(false, std::string(name(r.form)) + " needs a declared or measured link rate (cost unprofiled)");
    a.step_link_bytes = step_link_bytes(r.form, inv, r.slots);
    a.step_link_us = static_cast<double>(a.step_link_bytes) / costs.link_bytes_per_s * 1e6;
    if (!std::isfinite(a.step_link_us)) return finish(false, "resident link time exceeds the cost range");
    if (costs.single_step_us > 0.0 && a.step_link_us >= costs.single_step_us)
        return finish(false, std::string(name(r.form)) + " link time per step " + std::to_string(a.step_link_us) +
                                 " us reaches the one-node step " + std::to_string(costs.single_step_us) + " us");
    inv.profile = r.profile;
    Spec spec;
    spec.model = inv.model;
    spec.topology = topology;
    spec.link = r.link;
    spec.nodes = 2;
    spec.context = r.context;
    spec.slots = r.slots;
    spec.profile = r.profile;
    a.plan = resolve_layer_pair(spec, devices, inv);
    if (a.plan.refused) return finish(false, std::string(name(r.form)) + " memory: " + a.plan.refusal);
    return finish(true, std::string(name(r.form)) + " admitted: " + std::to_string(a.step_link_bytes) + " B/step on the link");
}

// Owner of one layer's session state under a form. `both` = each rank keeps the whole layer state (tp2 replicates
// the recurrent and cache state; only the row partials cross).
enum class Owner : std::uint32_t { rank0 = 0, rank1 = 1, both = 2 };
[[nodiscard]] inline Owner owner(Form f, std::uint32_t layer, std::uint32_t cut, bool returned) {
    if (returned || !split_state(f)) return Owner::rank0;
    if (f == Form::tp2_resident) return Owner::both;
    return layer < cut ? Owner::rank0 : Owner::rank1;
}

// Both ranks make the same calls in order. Setup and symmetric operations use Exchange. The layer pipeline can
// take step instructions from the coordinator alone and return its existing result once the step completes.
class Session {
public:
    enum class State : std::uint32_t { closed, open, cancelled, returned, refused };
    Session(unsigned rank, Admission admission, Exchange exchange)
        : rank_(rank), a_(std::move(admission)), x_(std::move(exchange)) {
        if (rank_ > 1) throw std::invalid_argument("resident pair rank must be 0 or 1");
        if (!split_state(a_.form)) throw std::invalid_argument("resident session needs tp2-resident or layer-pair-serve");
    }
    // Both ranks present the route digest and epoch; any difference refuses the session on both ranks.
    bool open() {
        if (state_ != State::closed) throw std::logic_error("resident session open outside closed state");
        const auto peer = swap(Kind::open, 0);
        if (!a_.admitted || peer.kind != Kind::open || peer.epoch != epoch_ || peer.digest != digest_bytes()) {
            state_ = State::refused;
            refusal_ = !a_.admitted ? "local admission refused: " + a_.reason : "ranks disagree on the resident route";
            return false;
        }
        state_ = State::open;
        return true;
    }
    // One decode step boundary. Either rank's cancel ends the session on both ranks; returns true to continue.
    bool step(bool cancel) {
        if (state_ != State::open) throw std::logic_error("resident session step outside open state");
        const auto peer = swap(cancel ? Kind::cancel : Kind::step, ++steps_);
        check_step(peer);
        return finish_step(cancel || peer.kind == Kind::cancel);
    }

    template <class Send, class Receive>
    bool coordinator_step(bool cancel, const Send& send, const Receive& receive) {
        if (state_ != State::open || a_.form != Form::layer_pair_serve)
            throw std::logic_error("resident coordinator step requires an open layer pair");
        if (rank_ == 1 && cancel) throw std::logic_error("resident coordinator step cancellation requires rank 0");
        ++steps_;
        if (rank_ == 0) {
            const auto frame = encode(cancel ? Kind::cancel : Kind::step, steps_);
            send(frame);
        } else {
            Wire frame{};
            receive(frame);
            const auto peer = decode(frame);
            check_step(peer);
            cancel = peer.kind == Kind::cancel;
        }
        return finish_step(cancel);
    }
    // Return: rank 1 announces the state bytes it gives back; afterwards rank 0 owns every layer and decodes alone.
    std::uint64_t give_back(std::uint64_t local_state_bytes) {
        if (state_ != State::open) throw std::logic_error("resident session return outside open state");
        const auto peer = swap(Kind::give_back, rank_ == 1 ? local_state_bytes : 0);
        if (peer.kind != Kind::give_back) throw std::runtime_error("resident session return not mirrored by the peer");
        state_ = State::returned;
        returned_bytes_ = rank_ == 0 ? peer.arg : local_state_bytes;
        return returned_bytes_;
    }
    // A new epoch after cancel or return: the route is agreed again before any state is placed.
    bool reopen() {
        if (state_ != State::cancelled && state_ != State::returned)
            throw std::logic_error("resident session reopen needs a cancelled or returned session");
        ++epoch_;
        steps_ = 0;
        returned_bytes_ = 0;
        state_ = State::closed;
        return open();
    }
    [[nodiscard]] State state() const { return state_; }
    [[nodiscard]] std::uint32_t epoch() const { return epoch_; }
    [[nodiscard]] const std::string& refusal() const { return refusal_; }
    [[nodiscard]] std::uint64_t returned_bytes() const { return returned_bytes_; }
    [[nodiscard]] Owner owner_of(std::uint32_t layer) const {
        if (layer >= a_.layers) throw std::out_of_range("resident session layer outside the model");
        return owner(a_.form, layer, a_.cut, state_ == State::returned);
    }
    // Whether this rank holds the given layer's state now.
    [[nodiscard]] bool holds(std::uint32_t layer) const {
        const auto o = owner_of(layer);
        return o == Owner::both || static_cast<std::uint32_t>(o) == rank_;
    }

private:
    enum class Kind : std::uint32_t { open = 1, step = 2, cancel = 3, give_back = 4 };
    struct Frame { Kind kind{}; std::uint32_t epoch = 0; std::array<char, 16> digest{}; std::uint64_t arg = 0; };
    using Wire = std::array<std::byte, kControlFrameBytes>;
    std::array<char, 16> digest_bytes() const {
        std::array<char, 16> d{};
        std::copy_n(a_.digest.begin(), std::min<std::size_t>(a_.digest.size(), d.size()), d.begin());
        return d;
    }
    Wire encode(Kind kind, std::uint64_t arg) const {
        Wire out{};
        const auto k = static_cast<std::uint32_t>(kind);
        const auto d = digest_bytes();
        std::memcpy(out.data(), &k, 4);
        std::memcpy(out.data() + 4, &epoch_, 4);
        std::memcpy(out.data() + 8, d.data(), 16);
        std::memcpy(out.data() + 24, &arg, 8);
        return out;
    }
    static Frame decode(const Wire& in) {
        Frame f;
        std::uint32_t pk = 0;
        std::memcpy(&pk, in.data(), 4);
        f.kind = static_cast<Kind>(pk);
        std::memcpy(&f.epoch, in.data() + 4, 4);
        std::memcpy(f.digest.data(), in.data() + 8, 16);
        std::memcpy(&f.arg, in.data() + 24, 8);
        return f;
    }
    Frame swap(Kind kind, std::uint64_t arg) {
        const auto out = encode(kind, arg);
        Wire in{};
        x_(out, in);
        return decode(in);
    }
    void check_step(const Frame& peer) const {
        if (peer.epoch != epoch_ || peer.digest != digest_bytes() || peer.arg != steps_ ||
            (peer.kind != Kind::step && peer.kind != Kind::cancel))
            throw std::runtime_error("resident session step out of order");
    }
    bool finish_step(bool cancel) {
        if (cancel) state_ = State::cancelled;
        return !cancel;
    }
    unsigned rank_;
    Admission a_;
    Exchange x_;
    State state_ = State::closed;
    std::uint32_t epoch_ = 0;
    std::uint64_t steps_ = 0, returned_bytes_ = 0;
    std::string refusal_;
};

}  // namespace strix::deploy::resident

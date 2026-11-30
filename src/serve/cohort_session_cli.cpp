#include "strix/serve/cohort_session_cli.hpp"

#include "strix/serve/cohort_lane_store.hpp"
#include "strix/serve/lane_state_file.hpp"
#include "strix/session/checkpoint_io.hpp"
#include "strix/session/state_image.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace strix::serve {
namespace {

std::vector<std::uint8_t> as_bytes_of(std::span<const std::uint32_t> ids) {
    std::vector<std::uint8_t> out(ids.size() * 4U);
    for (std::size_t i = 0; i < ids.size(); ++i)
        for (unsigned b = 0; b < 4U; ++b) out[i * 4U + b] = static_cast<std::uint8_t>(ids[i] >> (8U * b));
    return out;
}

std::vector<std::uint32_t> ids_of(std::span<const std::uint8_t> bytes) {
    if (bytes.size() % 4U != 0U) throw std::runtime_error("session cli: a token file of a partial id");
    std::vector<std::uint32_t> out(bytes.size() / 4U);
    for (std::size_t i = 0; i < out.size(); ++i)
        for (unsigned b = 0; b < 4U; ++b) out[i] |= std::uint32_t{bytes[i * 4U + b]} << (8U * b);
    return out;
}

void write_ids(const std::string& output, std::span<const std::uint32_t> ids) {
    const auto bytes = as_bytes_of(ids);
    session::checkpoint_io::atomic_write(output + ".u32", std::as_bytes(std::span(bytes)));
    const auto h = session::state_image::fnv64(std::as_bytes(std::span(bytes)));
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
    session::checkpoint_io::atomic_write(output + ".fnv64", std::as_bytes(std::span(hex, 16)));
}

std::vector<std::uint32_t> run_job(CohortSession& session, GenerationQueue& queue, std::vector<std::uint32_t> prompt,
                                   std::uint32_t max_tokens, const std::string& id) {
    GenerationJob job;
    job.prompt = std::move(prompt);
    job.max_tokens = max_tokens;
    job.session_id = id;
    auto ticket = queue.submit(std::move(job));
    for (;;) {
        const auto snap = queue.snapshot();
        if (snap.running == 0 && snap.queued == 0) break;
        session.runtime().step(false);
    }
    bool done = false;
    auto ids = ticket->wait(std::chrono::milliseconds(0), done, false);
    if (!done || !ticket->error().empty())
        throw std::runtime_error("session cli: the request failed: " + (done ? ticket->error() : std::string("not finished")));
    return ids;
}

std::string history_layout(const std::string& id) { return "cohort-cli-history/v1|" + id; }

} // namespace

std::vector<std::uint32_t> read_token_file(const std::string& path) {
    std::vector<std::uint8_t> raw;
    session::checkpoint_io::read(path, raw, session::checkpoint_io::DirectIo::buffered, false);
    return ids_of(raw);
}

CohortCliResult run_cohort_cli(CohortSession& session, GenerationQueue& queue, const CohortCliOptions& o,
                               const std::function<std::shared_ptr<const CohortTurn>(const std::string&)>& turn_of) {
    auto* home = session.lane_store();
    const auto turn = turn_of ? turn_of(o.id) : nullptr;
    if (home == nullptr || !turn) throw std::runtime_error("session cli: this server keeps no named sessions");
    CohortCliResult result;
    if (!o.load.empty()) {
        result.history = ids_of(lane_state_file::read(o.load + "/history", history_layout(o.id)));
        if (!home->load_turn(*turn, o.load)) throw std::runtime_error("session cli: the saved session does not fit the home");
    } else {
        if (o.prompt.empty()) throw std::runtime_error("session cli: a prompt or a saved session is needed");
        result.history = read_token_file(o.prompt);
        const auto ids = run_job(session, queue, result.history, o.generate, o.id);
        result.history.insert(result.history.end(), ids.begin(), ids.end());
    }
    if (!o.save.empty()) {
        if (!home->save_turn(*turn, o.save)) throw std::runtime_error("session cli: no kept turn to save");
        lane_state_file::write(o.save + "/history", history_layout(o.id), as_bytes_of(result.history));
    }
    std::vector<std::uint32_t> suffix;
    if (!o.suffix.empty()) {
        suffix = read_token_file(o.suffix);
        auto prompt = result.history;
        prompt.insert(prompt.end(), suffix.begin(), suffix.end());
        const auto before = home->stats().restored_rows;
        result.suffix_ids = run_job(session, queue, std::move(prompt), o.suffix_generate, o.id);
        result.restored = home->stats().restored_rows - before;
        if (!o.output.empty()) write_ids(o.output, result.suffix_ids);
    }
    if (!o.control_output.empty()) {
        // a never-saved control: the same turns cold (no session id, so the home restores nothing)
        if (!o.load.empty() || o.prompt.empty() || o.suffix.empty())
            throw std::runtime_error("session cli: a never-saved control needs prompt and suffix");
        auto prompt = read_token_file(o.prompt);
        const auto first = run_job(session, queue, prompt, o.generate, {});
        prompt.insert(prompt.end(), first.begin(), first.end());
        prompt.insert(prompt.end(), suffix.begin(), suffix.end());
        result.control_ids = run_job(session, queue, std::move(prompt), o.suffix_generate, {});
        write_ids(o.control_output, result.control_ids);
    }
    return result;
}

} // namespace strix::serve

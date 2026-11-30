// Lane overlap of a two-stage layer split (include/strix/pair/lane_overlap.hpp): order of issues and finishes, and a
// threaded two-stage pair over one-message channels that must return the serial loop's ids without deadlock.
#include "strix/pair/lane_overlap.hpp"

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

struct Event {
    char kind;  // 'i' issue, 'f' finish
    std::size_t lane;
    bool operator==(const Event&) const = default;
};

std::vector<Event> trace(std::size_t lanes, const std::vector<bool>& overlappable, bool overlap, std::size_t* count) {
    std::vector<Event> events;
    const auto n = strix::pair::overlap_two_stage_lanes(
        lanes, [&](std::size_t i) { events.push_back({'i', i}); }, [&](std::size_t i) { events.push_back({'f', i}); },
        [&](std::size_t i) { return static_cast<bool>(overlappable.at(i)); }, overlap);
    if (count) *count = n;
    return events;
}

// A bounded channel of `capacity` messages (1 = the least buffering a transport can have and still accept a send).
struct Message {
    char op;  // 'v' verify (stage 0 done), 'c' commit, 'r' reply, 'x' end
    std::uint32_t lane;
    std::uint64_t value;
};
class Channel {
public:
    explicit Channel(std::size_t capacity) : capacity_(capacity) {}
    void send(const Message& m) {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return queue_.size() < capacity_; });
        queue_.push_back(m);
        cv_.notify_all();
    }
    Message receive() {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return !queue_.empty(); });
        const auto m = queue_.front();
        queue_.pop_front();
        cv_.notify_all();
        return m;
    }
private:
    std::size_t capacity_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Message> queue_;
};

std::uint64_t mix(std::uint64_t a, std::uint64_t b) { return (a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2))) * 0xff51afd7ed558ccdULL; }

// Lead = stage 0, follower = last stage. Each lane carries its own history on both ranks; stage 0's row depends on the
// lane's committed ids, the last stage's id on its own lane history and the row. The follower serves commands in
// arrival order and refuses a verify on a lane with a staged (uncommitted) row, like follow_window.
std::vector<std::vector<std::uint64_t>> run_pair(std::size_t lanes, std::size_t steps, bool overlap,
                                                  const std::vector<bool>& overlappable, std::size_t capacity) {
    Channel down(capacity), up(capacity);
    std::thread follower([&] {
        std::vector<std::uint64_t> history(lanes, 7U);
        std::vector<bool> staged(lanes, false);
        std::vector<std::uint64_t> last(lanes, 0U);
        for (;;) {
            const auto m = down.receive();
            if (m.op == 'x') return;
            if (m.op == 'v') {
                if (staged.at(m.lane)) throw std::runtime_error("verify on a staged lane");
                staged[m.lane] = true;
                last[m.lane] = mix(history[m.lane], m.value);
                up.send({'r', m.lane, last[m.lane] % 1000U});
            } else if (m.op == 'c') {
                if (!staged.at(m.lane)) throw std::runtime_error("commit without a staged row");
                staged[m.lane] = false;
                history[m.lane] = last[m.lane];
            }
        }
    });
    std::vector<std::uint64_t> lead_history(lanes, 11U), token(lanes, 1U);
    std::vector<std::vector<std::uint64_t>> ids(lanes);
    std::string error;
    try {
        for (std::size_t s = 0; s < steps; ++s) {
            strix::pair::overlap_two_stage_lanes(
                lanes,
                [&](std::size_t i) {
                    lead_history[i] = mix(lead_history[i], token[i]);
                    down.send({'v', static_cast<std::uint32_t>(i), lead_history[i]});
                },
                [&](std::size_t i) {
                    const auto r = up.receive();
                    if (r.lane != i) throw std::runtime_error("reply out of issue order");
                    token[i] = r.value;
                    ids[i].push_back(r.value);
                    down.send({'c', static_cast<std::uint32_t>(i), 0U});
                },
                [&](std::size_t i) { return static_cast<bool>(overlappable.at(i)); }, overlap);
        }
    } catch (const std::exception& e) {
        error = e.what();
    }
    down.send({'x', 0U, 0U});
    follower.join();
    if (!error.empty()) throw std::runtime_error(error);
    return ids;
}
}  // namespace

int main() try {
    {  // all lanes overlappable: issue i+1 before finish i, at most two in flight, finishes in issue order
        std::size_t n = 0;
        const auto events = trace(4, {true, true, true, true}, true, &n);
        const std::vector<Event> want{{'i', 0}, {'i', 1}, {'f', 0}, {'i', 2}, {'f', 1}, {'i', 3}, {'f', 2}, {'f', 3}};
        require(events == want, "overlapped order: issue i+1, then finish i");
        require(n == 3U, "three lanes finished after their successor's issue");
    }
    {  // switched off: the serial loop
        std::size_t n = 9;
        const auto events = trace(3, {true, true, true}, false, &n);
        const std::vector<Event> want{{'i', 0}, {'f', 0}, {'i', 1}, {'f', 1}, {'i', 2}, {'f', 2}};
        require(events == want, "overlap off = issue, finish per lane");
        require(n == 0U, "nothing overlapped when off");
    }
    {  // a lane that is not overlappable is finished before anything else is issued
        const auto events = trace(4, {true, false, true, true}, true, nullptr);
        const std::vector<Event> want{{'i', 0}, {'i', 1}, {'f', 0}, {'f', 1}, {'i', 2}, {'i', 3}, {'f', 2}, {'f', 3}};
        require(events == want, "lane 1 (not overlappable) finishes before lane 2 is issued");
    }
    {  // one lane and no lanes
        require(trace(1, {true}, true, nullptr) == std::vector<Event>{{'i', 0}, {'f', 0}}, "one lane = serial");
        require(trace(0, {}, true, nullptr).empty(), "no lanes, no events");
    }
    {  // threaded pair over one-message channels: same ids as serial, no deadlock, every lane independent
        for (const std::size_t lanes : {1U, 2U, 3U, 8U}) {
            const std::vector<bool> all(lanes, true);
            std::vector<bool> mixed(lanes, true);
            mixed[0] = false;  // e.g. a lane feeding the drafter, or a sampled lane
            const auto serial = run_pair(lanes, 40, false, all, 1);
            require(run_pair(lanes, 40, true, all, 1) == serial, "overlapped ids == serial ids (capacity 1)");
            require(run_pair(lanes, 40, true, mixed, 1) == serial, "mixed lanes: ids == serial ids");
            require(run_pair(lanes, 40, true, all, 4) == serial, "overlapped ids == serial ids (capacity 4)");
        }
    }
    std::puts("pair lane overlap tests PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "pair lane overlap tests FAIL: %s\n", e.what());
    return 1;
}

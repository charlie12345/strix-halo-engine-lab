#pragma once
// Lane overlap of a two-stage layer split serving several independent requests (host only, model- and
// vendor-agnostic).
//
// A layer split decodes one request serially: stage 0, hop, last stage (+ head), id back. With N resident requests
// a cohort step that runs the lanes one after another costs N x (a + hop + b + back) and one device is always idle.
// The lanes are independent, so stage 0 can run lane i+1 while the last stage runs lane i: the step then costs about
// a + N x max(a, b) + hops. Every lane runs the same kernels on the same rows and the same lane state as alone, so the
// ids are the serial loop's (EXACT); only the order of the wire commands changes.
//
// issue(i)   : the lane's stage-0 work and its sends (command + seam).
// finish(i)  : the lane's reply from the last stage (+ its commit).
// overlappable(i): lane i may stay in flight while lane i+1 is issued. A lane is overlappable only when
//   - its finish touches no device state the next lane's forward overwrites, on either rank (e.g. a commit that keeps
//     every staged row is host bookkeeping; a drafter that reads the last forward's hidden rows is not), and
//   - the last stage's reply to it is small enough for the transport to buffer while stage 0 is still sending the
//     next lane's seam (an id: yes; a vocabulary of scores: no).
// At most two lanes are in flight, and finishes keep the issue order, so a last stage that serves commands in arrival
// order needs no change. Deadlock-free under those two conditions: a stage 0 blocked sending lane i+1 waits only for
// the last stage to finish lane i and post its small reply.
// Home: shared (strix/pair); first binder: the ERNIE pair serve lanes (src/ernie/serve/hip_session.hip).
#include <cstddef>
#include <optional>

namespace strix::pair {

// Runs issue(i) then finish(i) for every lane i in [0, lanes), finishes in issue order. When `overlap` is set, a lane
// with overlappable(i) is finished after issue(i + 1); any other lane is finished before the next issue. Returns the
// number of lanes that were finished after their successor's issue (0 when nothing overlapped).
template <class Issue, class Finish, class Overlappable>
std::size_t overlap_two_stage_lanes(std::size_t lanes, Issue&& issue, Finish&& finish, Overlappable&& overlappable,
                                    bool overlap = true) {
    std::optional<std::size_t> pending;
    std::size_t overlapped = 0;
    for (std::size_t i = 0; i < lanes; ++i) {
        issue(i);
        if (pending) {
            finish(*pending);
            pending.reset();
            ++overlapped;
        }
        if (overlap && i + 1U < lanes && overlappable(i)) pending = i;
        else finish(i);
    }
    return overlapped;
}

}  // namespace strix::pair

#pragma once

// A named switch set: one process switch with one value (for example STRIX_SERVE_PRESET=wide) that binds a fixed list
// of member switches through the ordinary profile lookup, so the levers keep their own admission, identities and receipts.
// An explicit member value in the environment wins over the set (the set only fills unset members). Members the
// tree does not define (present() false) are listed in the receipt as absent: a ticket sets them explicitly. A member
// may carry a backend capability: on any other backend it is skipped (listed as skipped, never bound).

#include "strix/engine_profile.hpp"

#include <functional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::profile::switch_set {

struct Member {
    std::string_view env;
    std::string_view value;
    std::string_view backend{};  // empty = every backend; otherwise the only backend the member applies to
};

// Whether the member applies on `backend` (an empty backend argument means the caller does not filter).
[[nodiscard]] constexpr bool applies(const Member& m, std::string_view backend) noexcept {
    return m.backend.empty() || backend.empty() || m.backend == backend;
}

struct Set {
    std::string_view env;    // the set's own switch
    std::string_view value;  // the value that turns it on; unset, empty or "0" leaves it off, any other value throws
    std::string_view name;   // receipt tag
    std::span<const Member> members;
};

[[nodiscard]] inline bool requested(const Lookup& source, const Set& set) {
    const char* v = environment(source, set.env);
    if (!v || !*v || std::string_view(v) == "0") return false;
    if (std::string_view(v) != set.value)
        throw std::invalid_argument(std::string(set.env) + " expects " + std::string(set.value) + " (got '" + v + "')");
    return true;
}

// The members the set binds: present in the tree and not set explicitly.
[[nodiscard]] inline std::vector<Member> bound_members(const Lookup& source, const Set& set,
                                                       const std::function<bool(std::string_view)>& present,
                                                       std::string_view backend = {}) {
    std::vector<Member> out;
    for (const auto& m : set.members)
        if (applies(m, backend) && present(m.env) && !environment(source, m.env)) out.push_back(m);
    return out;
}

// Lookup with the set's members filled in; one receipt line names every member and how it bound.
[[nodiscard]] inline Lookup bind(Lookup source, const Set& set, const std::function<bool(std::string_view)>& present,
                                 std::ostream* receipt = nullptr, std::string_view backend = {}) {
    if (!requested(source, set)) return source;
    auto bound = bound_members(source, set, present, backend);
    if (receipt) {
        std::string line = "[" + std::string(set.name) + "] " + std::string(set.value) + " members:";
        for (const auto& m : set.members) {
            const char* given = environment(source, m.env);
            line += " " + std::string(m.env) + "=";
            line += given                  ? std::string(given) + "(explicit)"
                    : !applies(m, backend) ? std::string(m.value) + "(skipped: " + std::string(m.backend) + " only)"
                    : present(m.env)       ? std::string(m.value) + "(bound)"
                                           : std::string(m.value) + "(absent)";
        }
        *receipt << line << '\n';
    }
    if (bound.empty()) return source;
    return [source = std::move(source), bound = std::move(bound)](const char* key) -> const char* {
        for (const auto& m : bound)
            if (m.env == key) return m.value.data();
        return environment(source, key);
    };
}

}  // namespace strix::profile::switch_set

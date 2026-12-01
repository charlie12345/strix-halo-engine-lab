#pragma once

namespace strix::serve {

enum class ResidentAppendKind { prefill, decode, verify };

struct ResidentDraftProjectionBinding {
    ResidentAppendKind kind;
    unsigned rows;
    bool packed, wide, force_wide;
    bool operator==(const ResidentDraftProjectionBinding&) const = default;
};

}  // namespace strix::serve

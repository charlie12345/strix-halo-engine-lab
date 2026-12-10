#pragma once
// Compatibility include for the serial CLI; HTTP and CLI bind the same model-owned media input.
#include "inkling2/inkling2_mini_media.hpp"

namespace strix::inkling2::cli {
using ::strix::inkling2::kMiniVisionConfigBytes;
using ::strix::inkling2::MiniVisionCheckpoint;
using ::strix::inkling2::read_mini_vision_checkpoint;
using ::strix::inkling2::make_mini_media;
using ::strix::inkling2::MiniMediaInput;
using ::strix::inkling2::open_mini_media;
using ::strix::inkling2::MiniMediaOpener;
using ::strix::inkling2::mini_media_opener;
}  // namespace strix::inkling2::cli

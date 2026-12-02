#pragma once

#include "inkling2_mini_resident_cohort.hpp"
#include "serve/resident_decoder_impl.hpp"
#include "serve/resident_forward_programs_impl.hpp"

namespace strix::serve {

template class ResidentForwardPrograms<inkling2::MiniForwardBackend>;
template class ResidentDecoder<inkling2::MiniResidentModel>;
template class FixedKvCohort<inkling2::MiniResidentDecoder>;

}  // namespace strix::serve

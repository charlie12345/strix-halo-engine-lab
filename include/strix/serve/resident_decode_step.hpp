#pragma once

#include "strix/engine_profile.hpp"
#include "strix/exec/cohort_programs.hpp"
#include "strix/serve/controller_fusion.hpp"
#include "strix/session/kv_precision.hpp"

#include <ostream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strix::serve {

// This plan is selected at startup. Existing profiles keep their own
// defaults unless the complete plan is requested.
inline constexpr auto kResidentDecodeStepControl = "STRIX_RESIDENT_DECODE_STEP";
inline constexpr std::string_view kResidentDecodeStepIdentity = "resident-cuda-batched-step@1";

struct ResidentDecodeStepSettings {
    std::string_view grouped_moe;
    std::string_view block_scaled_moe;
    std::string_view coda;
    std::string_view head;
    std::string_view attention;
    std::string_view drafter;
    std::string_view pack_queries;
    std::string_view split_attention;
};

struct ResidentDecodeStepPlan {
    bool enabled{};
    bool turbo{};
    bool moe{};
    bool head{};
    bool attention{};
    bool controller{};
    bool kv{};
    bool graphs{};
    bool async{};
    bool draft{};

    [[nodiscard]] constexpr bool block_scaled() const noexcept { return moe && turbo; }
    [[nodiscard]] constexpr bool packed_decode(bool incumbent) const noexcept { return incumbent || moe; }

    [[nodiscard]] static ResidentDecodeStepPlan resolve(profile::Name tier, bool cuda,
                                                          const profile::Lookup& source = {}) {
        if (!cuda || (tier != profile::Name::fast && tier != profile::Name::turbo)) return {};
        const auto flag = [&](const char* key, bool fallback) {
            return envcfg::parse_flag(profile::environment(source, key), fallback, EnvFlagMatch::exact);
        };
        if (!flag(kResidentDecodeStepControl, false)) return {};
        return {true, tier == profile::Name::turbo,
            flag("STRIX_RESIDENT_DECODE_STEP_MOE", true),
            flag("STRIX_RESIDENT_DECODE_STEP_HEAD", true),
            flag("STRIX_RESIDENT_DECODE_STEP_ATTENTION", true),
            flag("STRIX_RESIDENT_DECODE_STEP_CONTROLLER", true),
            flag("STRIX_RESIDENT_DECODE_STEP_KV", true),
            flag("STRIX_RESIDENT_DECODE_STEP_GRAPHS", true),
            flag("STRIX_RESIDENT_DECODE_STEP_ASYNC", true),
            flag("STRIX_RESIDENT_DECODE_STEP_DRAFT", true)};
    }

    // Roles are model bindings. The selected values go through the ordinary
    // profile resolver so admission and its configuration receipt agree.
    [[nodiscard]] profile::Lookup bind(profile::Lookup source, ResidentDecodeStepSettings settings) const {
        if (!enabled) return source;
        return [plan = *this, source = std::move(source), settings](const char* key) -> const char* {
            const std::string_view name(key);
            if (plan.moe && name == settings.grouped_moe) return plan.block_scaled() ? "0" : "all";
            if (plan.moe && name == settings.block_scaled_moe) return plan.block_scaled() ? "1" : "0";
            if (plan.block_scaled() && name == settings.coda) return "optimal21";
            if (plan.head && name == settings.head) return plan.turbo ? "1" : "w8a8";
            if (plan.attention && (name == settings.attention || name == settings.pack_queries ||
                                   name == settings.split_attention)) return "1";
            if (name == settings.drafter) return plan.draft ? "1" : "0";
            return profile::environment(source, key);
        };
    }

    [[nodiscard]] constexpr bool target_graphs(bool allowed) const noexcept {
        return allowed && (!enabled || graphs);
    }

    [[nodiscard]] constexpr bool async_output(bool allowed) const noexcept {
        return allowed && (!enabled || async);
    }

    void require_native(bool native) const {
        if (enabled && !native) throw std::invalid_argument("the resident decode step requires CUDA SM120");
    }

    void report(std::ostream& out) const {
        if (enabled)
            out << "strix-resident-decode-step/v1 plan=" << kResidentDecodeStepIdentity
                << " moe=" << (!moe ? "incumbent" : turbo ? "block-scaled" : "grouped-bf16")
                << " head=" << head << " attention=" << attention << " controller=" << controller
                << " kv=" << kv << " graphs=" << graphs << " async=" << async << " draft=" << draft << '\n';
    }

    [[nodiscard]] constexpr exec::CohortProgramPolicy programs(exec::CohortProgramPolicy current) const noexcept {
        if (!enabled) return current;
        if (!graphs) {
            current.enabled = false;
            return current;
        }
        current.widths = exec::CohortWidthMode::classes;
        current.capture_output = true;
        current.capture_padded_output = head;
        current.power_of_two_widths = true;
        return current;
    }

    [[nodiscard]] constexpr ResidentCudaControllerBand controller_band(ResidentCudaControllerBand current) const noexcept {
        return controller ? ResidentCudaControllerBand::all : current;
    }

    // The CUDA quantized-paged fault guard remains authoritative. Select its
    // compact codec only for the already explicit NVFP4 request under TURBO.
    [[nodiscard]] constexpr bool paged_default(const session::kv_precision::Request& request) const noexcept {
        return kv && (!request.value || request.native || request.value == session::kv_precision::Precision::bf16 ||
                      (turbo && request.value == session::kv_precision::Precision::nvfp4));
    }

    [[nodiscard]] constexpr bool compact_kv(const session::kv_precision::Resolution& resolved, bool paged) const noexcept {
        using namespace session::kv_precision;
        return kv && turbo && paged && resolved.precision == Precision::nvfp4 &&
            resolved.source == Source::explicit_option;
    }

    void bind_kv(session::kv_precision::Resolution& resolved, bool paged) const {
        if (kv && !turbo && (resolved.precision == session::kv_precision::Precision::nvfp4 ||
                            resolved.precision == session::kv_precision::Precision::nvfp4_rne))
            throw session::kv_precision::RequestError("NVFP4 KV requires TURBO for the resident decode step");
        if (compact_kv(resolved, paged)) resolved.form = ::strix::kv::name(::strix::kv::Form::nvfp4_g16_paged);
    }
};

}  // namespace strix::serve

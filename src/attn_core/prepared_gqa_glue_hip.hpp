#pragma once

#include "prepared_gqa_glue.hpp"
#include "paged_prepared_kv.hpp"

#include "core/row_transforms.hpp"
#include "core/short_convolution.hpp"
#include "ops/norm/norm_device.hpp"
#include "ops/norm/rms_bf16_rows.hpp"

#include <hip/hip_runtime.h>

// HIP body of the grouped decode glue (see prepared_gqa_glue.hpp). Every stage calls the function of its separate
// launch: causal_conv::detail::convolve_channel (decode, one row), ops::norm::clip_head_lanes (the lane tree of
// clip_body), ops::norm::rmsnorm_wave_row (one wave per row of rmsnorm_wave_rows_kernel), and the
// row_transforms functors of the logits projection and of the sinks round. Only the block that owns an element runs it.
namespace strix::attn_core {
namespace glue_detail {

template <kv::Form Form>
struct PagedGlueArgs : PreparedGqaGlueArgs {
    static constexpr auto form = Form;
    attn::kv_grouped_rows::Pages pages;
};

template <class Shape>
__device__ __forceinline__ void store_prepared_head(const PreparedGqaGlueArgs& args, unsigned head,
                                                   unsigned lane, bool key) {
    if (!args.kv.keys || lane >= Shape::kHeadWidth) return;
    const auto position = args.device_position ? *args.device_position : args.position;
    if (!prepared_kv_position_valid(args.kv, position)) return;
    const auto channel = std::size_t{head} * Shape::kHeadWidth + lane;
    const auto offset = prepared_kv_offset(args.kv, Shape::kKvWidth, position);
    const auto value = (key ? args.key : args.value)[channel];
    const auto encoded = attn::cache_rows::encode(value);
    (key ? args.kv.keys : args.kv.values)[offset + channel] = encoded;
    if (args.kv.failure && !(attn::cache_rows::finite(value) && attn::cache_rows::finite(encoded)))
        atomicOr(args.kv.failure, 1U);
}

template <class Shape, kv::Form Form>
__device__ __forceinline__ void store_paged_head(const PagedGlueArgs<Form>& args, unsigned head, bool key) {
    static_assert(Shape::kHeadWidth == 128U);
    if (threadIdx.x >= 32U || paged_kv::failed_append(args.kv.failure)) return;
    const unsigned position = args.device_position ? *args.device_position : args.position;
    if (!prepared_kv_position_valid(args.kv, position)) return;
    constexpr attn::kv_grouped_rows::Row<Form> layout{Shape::kKvHeads, Shape::kHeadWidth};
    const attn::kv_grouped_rows::Lane lane{args.pages, position};
    auto* row = lane.write(args.kv.wrapped ? args.kv.slots : 0U, !key, layout.bytes());
    const auto* src = (key ? args.key : args.value) + std::size_t{head} * Shape::kHeadWidth;
    paged_kv::store_hip_head128<Form>({src}, layout.codes(row, head), layout.scales(row, head), args.kv.failure);
}

// The thread count of ops::norm::l2_clip_bf16 for a head of this width (device::decode_geometry::head_clip).
constexpr unsigned lane_tree(unsigned width) { return width <= 32U ? 32U : width <= 128U ? 128U : 256U; }
// The J of ops::norm::enqueue_rms_bf16_rows' wave-per-row form for a row of this width.
constexpr unsigned rms_waves(unsigned width) { return width <= 32U ? 1U : width <= 64U ? 2U : width <= 128U ? 4U : 8U; }

template <class Shape, bool Full, bool Check, class Args = PreparedGqaGlueArgs>
__global__ __launch_bounds__(PreparedGqaGluePlan<Shape>::kThreads) void prepared_gqa_glue_kernel(
    const Args args, const bool wide) {
    using Plan = PreparedGqaGluePlan<Shape>;
    namespace rt = core::row_transforms;
    static_assert(lane_tree(Shape::kHeadWidth) == Plan::kThreads && lane_tree(Shape::kRelativeWidth) == 32U);
    static_assert(rms_waves(Shape::kHeadWidth) <= 4U);
    constexpr bool Paged = requires { Args::form; };
    __shared__ float reductions[Plan::kThreads];
    const unsigned lane = threadIdx.x;
    const auto block = Plan::block(blockIdx.x);
    const unsigned head = block.head;
    const ops::norm::LogPositionScale scale = Full
        ? ops::norm::LogPositionScale{args.device_position ? *args.device_position : args.position,
                                     Shape::kPositionFloor, Shape::kPositionAlpha}
        : ops::norm::LogPositionScale{};
    const core::ShortConvolution conv_plan{Shape::kKvWidth, Shape::kConvTaps, Full ? Shape::kKvHeads : 0U, 1.0F,
                                           Full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};

    if (block.role == PreparedGqaGlueRole::query_clip) {
        const ops::norm::Bf16HeadClipArgs clip{args.query, args.query_gain, args.query, 1U, Shape::kQueryHeads,
                                               Shape::kHeadWidth, Shape::kAttentionEpsilon, Shape::kQkClip, scale};
        ops::norm::clip_head_lanes<lane_tree(Shape::kHeadWidth)>(clip, head, 0U, reductions, lane);
        if (lane == 0U) {  // the sinks round, one element per query head
            if constexpr (Check) rt::CheckedBf16Round{args.sinks, args.failure}(head);
            else rt::Bf16Round{args.sinks}(head);
        }
    } else if (block.role == PreparedGqaGlueRole::key_chain) {
        const core::causal_conv::Args conv{1U, args.raw_keys, args.key_convolution, Full ? args.dynamic_keys : nullptr,
                                           args.key_history, args.key};
        if (lane < Shape::kHeadWidth)
            core::causal_conv::detail::convolve_channel<Full, true, false, true, core::causal_conv::OrderedOps>(
                conv_plan, conv, Shape::kHeadWidth, std::size_t{head} * Shape::kHeadWidth + lane, 0U, 1U);
        const ops::norm::Bf16HeadClipArgs clip{args.key, nullptr, args.key, 1U, Shape::kKvHeads, Shape::kHeadWidth,
                                               Shape::kAttentionEpsilon, Shape::kQkClip, {}};
        ops::norm::clip_head_lanes<lane_tree(Shape::kHeadWidth)>(clip, head, 0U, reductions, lane);
        if constexpr (Paged) {
            __syncthreads();  // the packing wave reads all clipped channels
            store_paged_head<Shape>(args, head, true);
        } else {
            store_prepared_head<Shape>(args, head, lane, true);
        }
    } else if (block.role == PreparedGqaGlueRole::value_chain) {
        const core::causal_conv::Args conv{1U, args.raw_values, args.value_convolution,
                                           Full ? args.dynamic_values : nullptr, args.value_history, args.value};
        if (lane < Shape::kHeadWidth)
            core::causal_conv::detail::convolve_channel<Full, true, true, true, core::causal_conv::OrderedOps>(
                conv_plan, conv, Shape::kHeadWidth, std::size_t{head} * Shape::kHeadWidth + lane, 0U, 1U);
        __syncthreads();  // the wave below reads the whole head, written by the other lanes
        if (lane < 32U)
            ops::norm::rmsnorm_wave_row<ops::norm::Bf16OrderedOperandsTraits, rms_waves(Shape::kHeadWidth)>(
                args.value, Shape::kHeadWidth, nullptr, typename ops::norm::Bf16OrderedOperandsTraits::ScaleFormat{},
                Shape::kHeadWidth, args.value_rms_epsilon, args.value,
                Shape::kHeadWidth, head, lane);
        if constexpr (Paged) {
            __syncthreads();
            store_paged_head<Shape>(args, head, false);
        } else if (args.kv.keys) {
            __syncthreads();  // the norm wrote the head from its first wave
            store_prepared_head<Shape>(args, head, lane, false);
        }
    } else {
        const ops::norm::Bf16HeadClipArgs clip{args.relative_features, args.relative_gain, args.relative_features, 1U,
                                               Shape::kQueryHeads, Shape::kRelativeWidth, Shape::kAttentionEpsilon,
                                               Shape::kRelativeClip, scale};
        ops::norm::clip_head_lanes<lane_tree(Shape::kRelativeWidth)>(clip, head, 0U, reductions, lane);
        if (args.relative_image) {
            __syncthreads();  // the logits of this head read all its clipped features
            constexpr unsigned outputs = Shape::kRelativeExtent;
            if constexpr (Shape::kRelativeWidth % 4U == 0U) {
                if (wide) {  // four adjacent outputs per element: the same per-output chain
                    using Wide = rt::ShortBf16Projection<Shape::kRelativeWidth, Check, 4U>;
                    const Wide body{args.relative_features, args.relative_bias, args.relative_logits, outputs,
                                    args.failure};
                    for (unsigned e = lane; e < outputs / 4U; e += Plan::kThreads)
                        body(std::size_t{head} * (outputs / 4U) + e);
                    return;
                }
            }
            using Narrow = rt::ShortBf16Projection<Shape::kRelativeWidth, Check, 1U>;
            const Narrow body{args.relative_features, args.relative_bias, args.relative_logits, outputs, args.failure};
            for (unsigned e = lane; e < outputs; e += Plan::kThreads) body(std::size_t{head} * outputs + e);
        }
    }
}

}  // namespace glue_detail

// Alignment and layout the wide logits form needs (the same test as the separate launch).
template <class Shape>
bool prepared_gqa_glue_wide(const PreparedGqaGlueArgs& args) {
    if constexpr (Shape::kRelativeWidth % 4U != 0U) {
        return false;
    } else {
        using Wide = core::row_transforms::ShortBf16Projection<Shape::kRelativeWidth, false, 4U>;
        return Wide::fits(args.relative_features, args.relative_bias, args.relative_logits, Shape::kRelativeExtent);
    }
}

template <class Shape>
hipError_t enqueue_prepared_gqa_glue(const PreparedGqaGlueArgs& args, hipStream_t stream,
                                    PreparedPagedKvDestination destination = {}) {
    using Plan = PreparedGqaGluePlan<Shape>;
    if (!args.query || !args.key || !args.value || !args.raw_keys || !args.raw_values || !args.key_convolution ||
        !args.value_convolution || !args.key_history || !args.value_history || !args.relative_features ||
        !args.sinks || !args.query_gain || !args.relative_gain || !(args.value_rms_epsilon > 0.0F) ||
        (args.full && (!args.dynamic_keys || !args.dynamic_values)) ||
        (args.relative_image && (!args.relative_logits || !args.relative_bias)))
        return hipErrorInvalidValue;
    const bool wide = args.relative_image && prepared_gqa_glue_wide<Shape>(args);
    if (destination) {
        if constexpr (Shape::kHeadWidth == 128U) {
            if (!args.failure || !args.kv.failure || args.kv.slots == 0U ||
                destination.pages.block_rows != attn::kv_grouped_rows::page_rows_for(destination.form))
                return hipErrorInvalidValue;
            const auto launch_paged = [&]<kv::Form Form> {
                using Paged = glue_detail::PagedGlueArgs<Form>;
                const Paged paged{args, destination.pages};
                if (args.full)
                    glue_detail::prepared_gqa_glue_kernel<Shape, true, true, Paged>
                        <<<Plan::kBlocks, Plan::kThreads, 0, stream>>>(paged, wide);
                else
                    glue_detail::prepared_gqa_glue_kernel<Shape, false, true, Paged>
                        <<<Plan::kBlocks, Plan::kThreads, 0, stream>>>(paged, wide);
                const auto status = hipGetLastError();
                if (status == hipSuccess) paged_kv::note_hip_store<Form, paged_kv::HipStore::fused_prepare>();
                return status;
            };
            switch (destination.form) {
                case kv::Form::int8_token: return launch_paged.template operator()<kv::Form::int8_token>();
                case kv::Form::int4_g16: return launch_paged.template operator()<kv::Form::int4_g16>();
                case kv::Form::nvfp4_g16_paged: return launch_paged.template operator()<kv::Form::nvfp4_g16_paged>();
                default: break;
            }
        }
        return hipErrorNotSupported;
    }
    const auto launch = [&]<bool Full, bool Check> {
        glue_detail::prepared_gqa_glue_kernel<Shape, Full, Check>
            <<<Plan::kBlocks, Plan::kThreads, 0, stream>>>(args, wide);
    };
    if (args.full) {
        if (args.failure) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
    } else {
        if (args.failure) launch.template operator()<false, true>();
        else launch.template operator()<false, false>();
    }
    return hipGetLastError();
}

}  // namespace strix::attn_core

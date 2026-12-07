/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

namespace trtmc::minimax_h3 {

inline constexpr std::array<std::string_view, 7> kTurboTailSections{
    "denoiser_tail_0_plan", "denoiser_tail_1_plan", "denoiser_tail_2_plan", "denoiser_tail_3_plan",
    "denoiser_tail_4_plan", "denoiser_tail_5_plan", "denoiser_tail_6_plan"};

inline bool is_denoiser_tail(std::string_view name) {
    return name == "denoiser_tail_plan" ||
           std::find(kTurboTailSections.begin(), kTurboTailSections.end(), name) !=
               kTurboTailSections.end();
}

inline bool should_retain_hot_engine(std::string_view name, bool retain_engines) {
    if (!retain_engines)
        return false;
    return name == "denoiser_head_plan" || is_denoiser_tail(name) ||
           name == "denoiser_finish_plan" || name == "vae_tile_decoder_plan" ||
           name == "audio_vae_decoder_plan";
}

inline bool uses_serial_execution_context(std::string_view name) {
    // The original-weight FirstBlockCache head, tail, and finish execute
    // strictly in sequence on one stream. The shared text and vision engines
    // also execute serially, including Ref2VA conditioning. Dynamic profiles
    // otherwise reserve max-shape activation memory for smaller requests.
    // Use the native TRT-RTX arena to size every context from its live shape;
    // the three split contexts additionally share one high-water allocation.
    return name == "denoiser_head_plan" || is_denoiser_tail(name) ||
           name == "denoiser_finish_plan" || name == "ref2va_denoiser_plan" ||
           name == "ref2va_dit_head_plan" || name == "ref2va_dit_tail_plan" ||
           name == "ref2va_dit_tail_1_plan" || name == "ref2va_dit_finish_plan" ||
           name == "text_encoder_plan" || name == "text_encoder_1_plan" ||
           name == "text_encoder_2_plan" || name == "text_encoder_3_plan" ||
           name == "text_encoder_4_plan" || name == "vision_encoder_plan";
}

inline std::int64_t staged_plan_weight_streaming_budget(std::string_view name,
                                                        std::int64_t bundle_budget_bytes,
                                                        bool retain_engines,
                                                        std::int64_t retained_tail_budget_bytes) {
    if (should_retain_hot_engine(name, retain_engines)) {
        if (name == "denoiser_head_plan" || name == "denoiser_finish_plan" ||
            name == "vae_tile_decoder_plan" || name == "audio_vae_decoder_plan") {
            return std::numeric_limits<std::int64_t>::max();
        }
        if (is_denoiser_tail(name))
            // The explicit retained-tail setting is allowed to exceed the
            // bundle's portable streaming default on high-memory systems.
            // TensorRT-RTX clamps the request to the engine's streamable
            // weight size, so this remains safe for smaller plans.
            return retained_tail_budget_bytes;
    }
    return (name == "denoiser_head_plan" || name == "denoiser_finish_plan") ? 0
                                                                            : bundle_budget_bytes;
}

} // namespace trtmc::minimax_h3

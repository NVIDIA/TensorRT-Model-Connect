/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace trtmc {

struct SpeechOutputPlan {
    int32_t effective_frames{0};
    int32_t extra_tail{0};
    int32_t output_frames{0};
    int32_t total_iters{0};
};

struct SpeechOutputPlanInput {
    int32_t sample_rate{0};
    float frame_rate{0.0F};
    int32_t num_frames{0};
    int32_t num_input_samples{0};
    int32_t input_sample_rate{0};
    int32_t tail_frames{0};
    int32_t max_output_frames{0};
    int32_t max_delay{0};
};

inline bool speech_tail_frames_valid_for_mode(bool listen_before_answer, int32_t tail_frames) {
    return !listen_before_answer || tail_frames > 0;
}

inline bool speech_output_plan_fits_temporal_capacity(const SpeechOutputPlan& plan,
                                                      int64_t available_steps,
                                                      bool starts_at_seed_offset) {
    if (plan.total_iters < 0 || available_steps < 0)
        return false;
    const int64_t seed_steps = starts_at_seed_offset && plan.total_iters > 0 ? 1 : 0;
    return static_cast<int64_t>(plan.total_iters) - seed_steps <= available_steps;
}

inline bool speech_listen_response_fits_plan(const SpeechOutputPlan& plan,
                                             bool listen_before_answer, int32_t listen_frames,
                                             int32_t starting_offset, int32_t max_delay) {
    if (!listen_before_answer)
        return true;
    if (listen_frames < 0 || starting_offset < 0 || max_delay < 0 ||
        listen_frames >= plan.total_iters)
        return false;
    const int64_t collected_before_response =
        std::max<int64_t>(0, static_cast<int64_t>(starting_offset) + listen_frames - 1 - max_delay);
    return collected_before_response < plan.output_frames;
}

inline SpeechOutputPlan ComputeSpeechOutputPlan(const SpeechOutputPlanInput& input) {
    const int32_t nominal_frame_size =
        (input.frame_rate > 0.0F) ? static_cast<int32_t>(std::lround(
                                        static_cast<float>(input.sample_rate) / input.frame_rate))
                                  : 0;
    int32_t nominal_input_frames = input.num_frames;
    if (nominal_frame_size > 0) {
        int64_t effective_input_samples = input.num_input_samples;
        if (input.input_sample_rate > 0 && input.input_sample_rate != input.sample_rate) {
            effective_input_samples =
                (effective_input_samples * input.sample_rate) / input.input_sample_rate;
        }
        nominal_input_frames = static_cast<int32_t>(
            (effective_input_samples + nominal_frame_size - 1) / nominal_frame_size);
    }

    SpeechOutputPlan plan;
    plan.effective_frames = std::min(input.num_frames, nominal_input_frames);
    plan.effective_frames = std::max(0, plan.effective_frames - 2);
    plan.extra_tail = std::max(0, input.tail_frames);

    int64_t target_frames =
        static_cast<int64_t>(plan.effective_frames) + static_cast<int64_t>(plan.extra_tail);
    target_frames = std::max<int64_t>(0, target_frames);
    plan.output_frames =
        std::min(static_cast<int32_t>(std::min<int64_t>(
                     target_frames, static_cast<int64_t>(std::numeric_limits<int32_t>::max()))),
                 input.max_output_frames);
    const int64_t total_iters = static_cast<int64_t>(plan.output_frames) + input.max_delay + 1;
    plan.total_iters = static_cast<int32_t>(
        std::clamp<int64_t>(total_iters, 0, std::numeric_limits<int32_t>::max()));
    return plan;
}

} // namespace trtmc

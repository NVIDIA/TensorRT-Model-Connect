/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/irodori_tts/runtime/geometry.h"

#include <cstdint>
#include <vector>

namespace trtmc::irodori_tts {

struct DurationLayout {
    std::vector<bool> silent;
    std::vector<std::int32_t> unit;
    std::vector<std::vector<std::int32_t>> scope_source;
};

DurationLayout build_duration_token_layout(const std::vector<std::int32_t>& text_ids,
                                           const std::vector<std::int8_t>& bracket_codes,
                                           const std::vector<std::int32_t>& scope_open_ids,
                                           const std::vector<std::int32_t>& scope_close_ids);

double sum_duration_frames(const std::vector<float>& hidden, const std::vector<float>& token_logits,
                           const std::vector<float>& scope_alpha, const DurationLayout& layout,
                           const DurationUnitHead& unit_head, std::int64_t hidden_dim,
                           float norm_eps);

std::int64_t find_flattening_point(const std::vector<float>& latent, std::int64_t num_frames,
                                   std::int64_t latent_dim, float target_value = 0.0F,
                                   std::int64_t window_size = 20, float std_threshold = 0.05F,
                                   float mean_threshold = 0.1F);

} // namespace trtmc::irodori_tts

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/glm_image/runtime/runtime_config.h"
#include "families/glm_image/runtime/scheduler.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::glm_image {

struct RotaryTable {
    std::vector<float> cos; // [seq_len * (rotary_dim / 2)]
    std::vector<float> sin; // [seq_len * (rotary_dim / 2)]
};

// Formats a T2I prompt exactly like GlmImageProcessor._build_prompt_with_target_shape.
std::string format_ar_t2i_prompt(std::string_view prompt, const RuntimeConfig& config);

// Builds prefill M-RoPE cos/sin for text positions [0..seq_len-1] (t == h == w == pos).
RotaryTable build_ar_prefill_rope(std::int32_t seq_len, const ArRuntimeConfig& ar);

// Builds 3D M-RoPE (t, h, w) coordinates for every decode step (preview grid, target grid, EOS).
std::vector<std::array<std::int32_t, 3>> build_ar_decode_positions(std::int32_t prefill_len,
                                                                   const RuntimeConfig& config);

// Computes cos/sin [rotary_dim / 2] for one 3D M-RoPE position (t, h, w).
RotaryTable build_ar_step_rope(const std::array<std::int32_t, 3>& pos, const ArRuntimeConfig& ar);

// Samples or argmax-selects one vision token in [0, vision_vocab_size).
// !do_sample or temperature == 0 is greedy argmax. When sampling, top_k == 0 uses the full
// vocabulary and top_k >= 1 retains all candidates >= the kth-largest logit (preserving ties).
std::int32_t sample_ar_token(const float* logits, std::int32_t vocab_size, bool do_sample,
                             double temperature, double top_p, std::int32_t top_k, SplitMix64& rng);

// 2x nearest-neighbor upsampling of [token_h, token_w] -> [2*token_h, 2*token_w].
std::vector<std::int32_t> upsample_prior_tokens_2x(const std::vector<std::int32_t>& tokens,
                                                   std::int32_t token_h, std::int32_t token_w);

} // namespace trtmc::glm_image

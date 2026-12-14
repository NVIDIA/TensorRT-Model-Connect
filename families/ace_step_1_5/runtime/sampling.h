/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::ace_step_1_5 {

// Instruction and caption template from ACE-Music/Ace-Step1.5 (MIT; see ../NOTICE).
inline std::string format_caption(std::string_view prompt) {
    if (prompt.empty() || prompt.size() > 16384)
        throw std::invalid_argument("ACE-Step 1.5 caption must contain 1 to 16384 UTF-8 bytes");
    return "# Instruction\nFill the audio semantic mask based on the given conditions:"
           "\n\n# Caption\n" +
           std::string(prompt) +
           "\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n"
           "- duration: 30 seconds\n<|endoftext|>\n";
}

struct CaptionInputs {
    std::vector<std::int32_t> prompt_ids;
    std::vector<float> condition_mask;
    std::size_t prompt_length = 0;
};

inline constexpr float kConditionMaskPadValue = -1e30F;

template <class TokenizerT>
inline CaptionInputs
prepare_caption_inputs(const TokenizerT& tokenizer, std::string_view prompt, std::int32_t eos_token,
                       std::size_t max_caption_tokens = 256, std::size_t prefix_tokens = 12) {
    if (max_caption_tokens == 0 ||
        prefix_tokens > std::numeric_limits<std::size_t>::max() - max_caption_tokens)
        throw std::invalid_argument("invalid ACE-Step 1.5 caption token budget");
    CaptionInputs out;
    out.prompt_ids = tokenizer.encode(format_caption(prompt), max_caption_tokens - 1);
    if (out.prompt_ids.size() >= max_caption_tokens)
        throw std::runtime_error("ACE-Step 1.5 tokenizer exceeded caption token budget");
    out.prompt_ids.push_back(eos_token);
    out.prompt_length = out.prompt_ids.size();
    out.prompt_ids.resize(max_caption_tokens, eos_token);
    out.condition_mask.assign(prefix_tokens + max_caption_tokens, kConditionMaskPadValue);
    std::fill_n(out.condition_mask.begin(), prefix_tokens + out.prompt_length, 0.0F);
    return out;
}

inline constexpr std::array<float, 9> turbo_sigmas() {
    std::array<float, 9> result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        const float t = 1.0F - static_cast<float>(i) / 8.0F;
        result[i] = 3.0F * t / (1.0F + 2.0F * t);
    }
    return result;
}

inline float round_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000U) != 0x7F800000U) {
        bits += 0x7FFFU + ((bits >> 16) & 1U);
        bits &= 0xFFFF0000U;
    }
    float rounded = 0;
    std::memcpy(&rounded, &bits, sizeof(rounded));
    return rounded;
}

// SplitMix64 by Sebastiano Vigna (2015), public domain / CC0 1.0 (see ../NOTICE).
inline std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t word = (state += 0x9e3779b97f4a7c15ULL);
    word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ULL;
    word = (word ^ (word >> 27)) * 0x94d049bb133111ebULL;
    return word ^ (word >> 31);
}

inline std::vector<float> sample_latents(std::uint64_t seed, std::size_t count) {
    const auto uniform = [&] {
        return (static_cast<double>(splitmix64(seed) >> 32) + 0.5) * 0x1p-32;
    };
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count;) {
        const double radius = std::sqrt(-2.0 * std::log(uniform()));
        const double angle = 6.2831853071795864769 * uniform();
        values[i++] = static_cast<float>(radius * std::cos(angle));
        if (i < count)
            values[i++] = static_cast<float>(radius * std::sin(angle));
    }
    return values;
}

inline std::vector<float> normalize_stereo(const float* planar, std::size_t frames) {
    float peak = 0;
    for (std::size_t i = 0; i < 2 * frames; ++i) {
        if (!std::isfinite(planar[i]))
            throw std::runtime_error("ACE-Step 1.5 decoder returned non-finite PCM");
        peak = std::max(peak, std::abs(planar[i]));
    }
    const float scale = 0.891250938F / std::max(peak, 1e-6F);
    std::vector<float> pcm(2 * frames);
    for (std::size_t i = 0; i < frames; ++i) {
        pcm[2 * i] = planar[i] * scale;
        pcm[2 * i + 1] = planar[frames + i] * scale;
    }
    return pcm;
}

} // namespace trtmc::ace_step_1_5

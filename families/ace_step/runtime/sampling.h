/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::ace_step {

inline std::string format_caption(std::string_view prompt) {
    if (prompt.empty() || prompt.size() > 16384)
        throw std::invalid_argument("ACE-Step caption must contain 1 to 16384 UTF-8 bytes");
    return "# Instruction\nFill the audio semantic mask based on the given conditions:"
           "\n\n# Caption\n" +
           std::string(prompt) +
           "\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n"
           "- duration: 30 seconds\n<|endoftext|>\n";
}

inline constexpr std::array<float, 9> turbo_sigmas() {
    std::array<float, 9> result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        const float t = 1.0F - static_cast<float>(i) / 8.0F;
        result[i] = 3.0F * t / (1.0F + 2.0F * t);
    }
    return result;
}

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
            throw std::runtime_error("ACE-Step decoder returned non-finite PCM");
        peak = std::max(peak, std::abs(planar[i]));
    }
    // The reference first removes clipping and then normalizes to -1 dBFS.
    // Fuse those two peak divisions in FP32 to keep large finite PCM finite.
    const float scale = 0.891250938F / std::max(peak, 1e-6F);
    std::vector<float> pcm(2 * frames);
    for (std::size_t i = 0; i < frames; ++i) {
        pcm[2 * i] = planar[i] * scale;
        pcm[2 * i + 1] = planar[frames + i] * scale;
    }
    return pcm;
}

} // namespace trtmc::ace_step

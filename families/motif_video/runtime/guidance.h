/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace trtmc::motif_video {
inline std::vector<float> adaptive_guidance(const std::vector<float>& conditional,
                                            const std::vector<float>& unconditional,
                                            std::vector<float>& momentum) {
    constexpr size_t channels = 16, frames = 3, pixels = 32 * 32,
                     count = channels * frames * pixels;
    if (conditional.size() != count || unconditional.size() != count)
        throw std::invalid_argument("motif_video APG input geometry");
    if (momentum.empty())
        momentum.assign(count, 0);
    if (momentum.size() != count)
        throw std::invalid_argument("motif_video APG state geometry");
    for (size_t i = 0; i < count; ++i)
        momentum[i] = (conditional[i] - unconditional[i]) + .1F * momentum[i];
    std::vector<float> result(count), clipped(count);
    for (size_t frame = 0; frame < frames; ++frame) {
        float norm2 = 0;
        double cond2 = 0;
        for (size_t channel = 0; channel < channels; ++channel)
            for (size_t p = 0; p < pixels; ++p) {
                const size_t i = (channel * frames + frame) * pixels + p;
                norm2 += momentum[i] * momentum[i];
                cond2 += static_cast<double>(conditional[i]) * conditional[i];
            }
        const float scale =
            norm2 == 0 ? 1.F : std::min(1.F, 12.F / static_cast<float>(std::sqrt(norm2)));
        const double inverse = 1. / std::max(std::sqrt(cond2), 1e-12);
        double dot = 0;
        for (size_t channel = 0; channel < channels; ++channel)
            for (size_t p = 0; p < pixels; ++p) {
                const size_t i = (channel * frames + frame) * pixels + p;
                clipped[i] = momentum[i] * scale;
                dot += static_cast<double>(clipped[i]) * (conditional[i] * inverse);
            }
        for (size_t channel = 0; channel < channels; ++channel)
            for (size_t p = 0; p < pixels; ++p) {
                const size_t i = (channel * frames + frame) * pixels + p;
                const double parallel = dot * (conditional[i] * inverse);
                const float parallel32 = static_cast<float>(parallel);
                const float orthogonal32 =
                    static_cast<float>(static_cast<double>(clipped[i]) - parallel);
                result[i] = conditional[i] + 8.F * (orthogonal32 + parallel32);
            }
    }
    return result;
}
} // namespace trtmc::motif_video

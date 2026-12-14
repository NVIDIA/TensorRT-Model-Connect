/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_video1_5/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::hunyuan_video1_5 {

std::vector<float> flow_match_sigmas(int steps, float shift) {
    if (steps < 1 || !std::isfinite(shift) || shift <= 0.0F)
        throw std::invalid_argument("Expected positive HunyuanVideo 1.5 steps and scheduler shift");
    std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const double sigma = static_cast<double>(steps - i) / steps;
        const double shifted = (static_cast<double>(shift) * sigma) /
                               ((1.0 - sigma) + static_cast<double>(shift) * sigma);
        const float value = static_cast<float>(shifted);
        if (!std::isfinite(value))
            throw std::invalid_argument("Nonfinite HunyuanVideo 1.5 flow-match sigma");
        sigmas[static_cast<std::size_t>(i)] = value;
    }
    sigmas[static_cast<std::size_t>(steps)] = 0.0F;
    for (int i = 0; i < steps; ++i) {
        if (!(sigmas[static_cast<std::size_t>(i)] > sigmas[static_cast<std::size_t>(i + 1)]))
            throw std::invalid_argument(
                "HunyuanVideo 1.5 flow-match schedule must be strictly descending in FP32");
    }
    return sigmas;
}

bool guidance_enabled(double scale) noexcept {
    if (!std::isfinite(scale))
        return false;
    // Matches Python math.isclose(scale, 1.0, rel_tol=1e-9, abs_tol=0.0).
    return std::abs(scale - 1.0) > 1e-9 * std::max(std::abs(scale), 1.0);
}

void apply_cfg(double scale, std::vector<float>& conditioned,
               const std::vector<float>& unconditioned) {
    if (!std::isfinite(scale) || scale < 0.0)
        throw std::invalid_argument("HunyuanVideo 1.5 guidance_scale must be finite and >= 0");
    if (unconditioned.size() != conditioned.size())
        throw std::invalid_argument("HunyuanVideo 1.5 guidance prediction shapes differ");
    if (!guidance_enabled(scale))
        return;
    for (std::size_t i = 0; i < conditioned.size(); ++i) {
        const double cond = conditioned[i];
        const double uncond = unconditioned[i];
        const double combined = uncond + scale * (cond - uncond);
        if (!std::isfinite(combined) || std::abs(combined) > std::numeric_limits<float>::max())
            throw std::runtime_error("Nonfinite HunyuanVideo 1.5 CFG prediction");
        conditioned[i] = static_cast<float>(combined);
    }
}

} // namespace trtmc::hunyuan_video1_5

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_image/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::hunyuan_image {

std::vector<float> flow_match_sigmas(int steps, float shift) {
    if (steps < 1 || !std::isfinite(shift) || shift <= 0.0F)
        throw std::invalid_argument("Expected positive HunyuanImage steps and scheduler shift");
    std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const double sigma = static_cast<double>(steps - i) / steps;
        // The equivalent 1 + (shift - 1) * sigma cancels at sigma=1 for small shifts.
        sigmas[i] = static_cast<float>((shift * sigma) / ((1.0 - sigma) + shift * sigma));
    }
    return sigmas;
}

void Guidance::apply(int step, std::vector<float>& conditioned,
                     const std::vector<float>& unconditioned) {
    if (config_.scale == 1.0F)
        return;
    if (unconditioned.size() != conditioned.size() ||
        (!momentum_.empty() && momentum_.size() != conditioned.size()))
        throw std::invalid_argument("HunyuanImage guidance prediction shapes differ");
    momentum_.resize(conditioned.size());

    // A BF16 prediction can exceed the range of FP32 squares, and a subtraction of two
    // finite predictions can exceed the range of FP32. Accumulate in double throughout APG.
    const bool projected = step > config_.projected_start_step && config_.projected_scale != 1.0F;
    double direction_square = 0.0;
    double update_square = 0.0;
    double update_dot_direction = 0.0;
    for (std::size_t i = 0; i < conditioned.size(); ++i) {
        const double direction = conditioned[i];
        const double delta = direction - unconditioned[i];
        momentum_[i] = delta + config_.momentum * momentum_[i];
        if (projected) {
            direction_square += direction * direction;
            const double update = momentum_[i];
            update_square += update * update;
            update_dot_direction += update * direction;
        } else {
            conditioned[i] = static_cast<float>(unconditioned[i] + config_.scale * delta);
        }
    }
    if (!projected)
        return;

    const double update_norm = std::sqrt(update_square);
    const double factor = config_.norm_threshold > 0.0F && update_norm > config_.norm_threshold
                              ? config_.norm_threshold / update_norm
                              : 1.0;
    const double direction_norm = std::max(1e-12, std::sqrt(direction_square));
    const double projection = update_dot_direction / direction_norm;
    for (std::size_t i = 0; i < conditioned.size(); ++i) {
        const double parallel = projection * (conditioned[i] / direction_norm);
        const double update = momentum_[i] + (static_cast<double>(config_.eta) - 1.0) * parallel;
        conditioned[i] =
            static_cast<float>(unconditioned[i] + (config_.projected_scale * factor) * update);
    }
}

} // namespace trtmc::hunyuan_image

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuandit/runtime/scheduler.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    using trtmc::hunyuandit::make_schedule;
    const auto steps = make_schedule(25);
    if (steps.size() != 25 || steps.front().timestep != 961 || steps[1].timestep != 921 ||
        steps.back().timestep != 1) {
        std::cerr << "Incorrect leading DDPM timesteps\n";
        return 1;
    }

    const auto& first = steps.front();
    // The reference values come from Diffusers' DDPM equations at steps 961 and 921.
    if (std::abs(first.apply(2.0F, 0.25F, -1.0F) - 0.3335450F) > 2.0e-5F) {
        std::cerr << "Incorrect velocity update or fixed-small variance\n";
        return 1;
    }

    if (first.apply_bf16(2.0F, 0.25F, -1.0F) != 0.333984375F) {
        std::cerr << "Expected a BF16 latent after the FP32 posterior update\n";
        return 1;
    }

    using trtmc::hunyuandit::classifier_free_guidance;
    using trtmc::hunyuandit::round_bf16;
    if (classifier_free_guidance(-0.72265625F, 0.734375F, 5.0F) != 6.53125F ||
        classifier_free_guidance(-0.98828125F, 0.00555419921875F, 5.0F) != 3.984375F) {
        std::cerr << "Incorrect BF16 guidance operation boundaries\n";
        return 1;
    }
    if (round_bf16(1.00390625F) != 1.0F || round_bf16(1.01171875F) != 1.015625F ||
        !std::isfinite(round_bf16(std::numeric_limits<float>::max())) ||
        !std::isfinite(round_bf16(-std::numeric_limits<float>::max()))) {
        std::cerr << "Incorrect BF16 ties-to-even or finite range\n";
        return 1;
    }

    const auto& last = steps.back();
    if (last.noise_scale != 1.0e-10F ||
        std::abs(last.apply(2.0F, 0.25F, 0.0F) - 1.9879605F) > 2.0e-5F) {
        std::cerr << "Incorrect final-step posterior\n";
        return 1;
    }

    try {
        (void)make_schedule(1000); // With offset 1, this would index past the last training step.
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "Accepted an out-of-range schedule\n";
    return 1;
}

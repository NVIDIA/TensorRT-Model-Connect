/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina/runtime/sampling.h"

#include <cstring>
#include <stdexcept>

namespace trtmc::lumina {

float round_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000U) == 0x7f800000U)
        return value;
    bits = (bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::vector<float> sigma_schedule(int64_t steps) {
    if (steps < 1 || steps > 1000)
        throw std::invalid_argument("Lumina-Next num_steps must be between 1 and 1000");
    std::vector<float> sigmas;
    sigmas.reserve(static_cast<std::size_t>(steps) + 1);
    if (steps == 1) {
        sigmas.push_back(1.0F);
    } else {
        // Evaluate the linspace as an exact integer ratio before rounding.
        // This keeps sigma values independent of floating-point contraction.
        const int64_t span = 1000 * (steps - 1);
        for (int64_t step = 0; step < steps; ++step)
            sigmas.push_back(static_cast<float>(static_cast<double>(span - 999 * step) /
                                                static_cast<double>(span)));
    }
    sigmas.push_back(0.0F);
    return sigmas;
}

float next_latent(float latent, float velocity, float sigma, float next_sigma) {
    // Round the scheduler's velocity scaling to the model type. The state
    // update itself is FP32, including cancellation with the current latent.
    const float scaled = round_bf16((sigma - next_sigma) * velocity);
    return round_bf16(latent + scaled);
}

float guided_velocity(float positive, float negative, float factor) {
    const float difference = round_bf16(positive - negative);
    return round_bf16(negative + round_bf16(factor * difference));
}

} // namespace trtmc::lumina

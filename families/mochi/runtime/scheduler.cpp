/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mochi/runtime/scheduler.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace trtmc::mochi {

std::vector<float> flow_sigmas(int steps) {
    if (steps < 2 || steps > 1000)
        throw std::invalid_argument("Mochi number of steps must be in [2, 1000]");
    constexpr double threshold = 0.025;
    const int linear_steps = steps / 2;
    const int quadratic_steps = steps - linear_steps;
    const double correction = linear_steps - threshold * steps;
    const double square = static_cast<double>(quadratic_steps) * quadratic_steps;
    const double a = correction / (linear_steps * square);
    const double b = threshold / linear_steps - 2.0 * correction / square;
    const double c = a * linear_steps * linear_steps;
    std::vector<float> sigmas;
    sigmas.reserve(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const double sigma =
            i < linear_steps ? i * threshold / linear_steps : a * i * i + b * i + c;
        // Diffusers casts the descending schedule to FP32 before inverting it.
        sigmas.push_back(1.0F - static_cast<float>(1.0 - sigma));
    }
    sigmas.push_back(1.0F);
    return sigmas;
}

float bf16_round(float value) noexcept {
    if (!std::isfinite(value))
        return value;
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U;
    std::memcpy(&value, &bits, sizeof(bits));
    return value;
}

float guided_prediction(float conditional, float unconditional, float scale) noexcept {
    return unconditional + scale * (conditional - unconditional);
}

float flow_step(float sample, float prediction, float delta) {
    const auto next = bf16_round(sample + delta * prediction);
    if (!std::isfinite(next))
        throw std::runtime_error("Mochi Euler step produced a non-finite latent");
    return next;
}

} // namespace trtmc::mochi

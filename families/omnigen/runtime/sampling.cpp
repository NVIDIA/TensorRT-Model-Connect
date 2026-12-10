/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omnigen/runtime/sampling.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace trtmc::omnigen {
namespace {

float narrow(double value) {
    if (std::abs(value) > std::numeric_limits<float>::max())
        return std::signbit(value) ? -std::numeric_limits<float>::infinity()
                                   : std::numeric_limits<float>::infinity();
    return static_cast<float>(value);
}

} // namespace

float round_bf16(float value) {
    std::uint32_t bits;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000U) == 0x7f800000U)
        return value;
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    bits &= 0xffff0000U;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float guided_velocity(float positive, float negative, float image, float text_scale,
                      float image_scale) {
    const double image_delta = static_cast<double>(image) - negative;
    const double text_delta = static_cast<double>(positive) - image;
    const auto rounded_image =
        round_bf16(narrow(static_cast<double>(round_bf16(narrow(image_delta))) * image_scale));
    const auto rounded_text =
        round_bf16(narrow(static_cast<double>(round_bf16(narrow(text_delta))) * text_scale));
    const auto base = round_bf16(narrow(static_cast<double>(negative) + rounded_image));
    const auto guided = round_bf16(narrow(static_cast<double>(base) + rounded_text));
    if (std::isfinite(guided))
        return guided;
    // The expanded FP64 expression avoids overflow and preserves a small base
    // when two large guidance contributions cancel.
    return round_bf16(narrow(negative + (image_scale * image_delta + text_scale * text_delta)));
}

float euler_step(float latent, float velocity, float sigma, float next) {
    const float delta = next - sigma;
    // Diffusers multiplies a scalar timestep delta by a BF16 velocity.
    const float update = round_bf16(delta * velocity);
    return round_bf16(latent + update);
}

std::vector<float> schedule(int steps) {
    if (steps < 1 || steps > 1000)
        throw std::invalid_argument("OmniGen steps must be in [1, 1000]");
    std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i)
        sigmas[i] = 1.0F - static_cast<float>(static_cast<double>(steps - i) / steps);
    sigmas.back() = 1.0F;
    return sigmas;
}

std::vector<float> gaussian_noise(std::size_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto uniform = [&] { return (static_cast<double>(rng()) + 0.5) * 0x1.0p-32; };
    constexpr double kTwoPi = 6.28318530717958647693;
    std::vector<float> noise(count);
    for (std::size_t i = 0; i < count; i += 2) {
        const double radius = std::sqrt(-2.0 * std::log(uniform()));
        const double angle = kTwoPi * uniform();
        noise[i] = static_cast<float>(radius * std::cos(angle));
        if (i + 1 < count)
            noise[i + 1] = static_cast<float>(radius * std::sin(angle));
    }
    return noise;
}

} // namespace trtmc::omnigen

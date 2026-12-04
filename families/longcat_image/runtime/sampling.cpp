/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_image/runtime/sampling.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::longcat_image {

float round_bf16(float value) {
    std::uint32_t bits;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    // Preserve NaN/Inf rather than wrapping the mantissa rounding into a new sign.
    if ((bits & 0x7f800000U) == 0x7f800000U)
        return value;
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    bits &= 0xffff0000U;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float decode_latent(float value) {
    constexpr double limit = static_cast<double>(std::numeric_limits<float>::max()) * kVaeScale;
    if (!std::isfinite(value) || std::abs(static_cast<double>(value)) > limit)
        throw std::runtime_error("LongCat scaled decoder latent must be finite");
    const float converted = round_bf16(round_bf16(value / kVaeScale) + kVaeShift);
    if (!std::isfinite(converted))
        throw std::runtime_error("LongCat scaled decoder latent must fit BF16");
    return converted;
}

std::vector<float> schedule(int steps, int image_tokens) {
    if (steps < 1 || steps > 1000 || image_tokens < 4096 || image_tokens > 4224)
        throw std::invalid_argument("invalid LongCat scheduler inputs");
    const double mu = 0.5 + (image_tokens - 256) * (1.15 - 0.5) / (4096 - 256);
    const float numerator = static_cast<float>(std::exp(mu));
    std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const float s = static_cast<float>(steps - i) / static_cast<float>(steps);
        sigmas[i] = numerator / (numerator + (1.0F / s - 1.0F));
    }
    return sigmas;
}

namespace {

std::vector<float> convert_layout(const std::vector<float>& input, int height, int width,
                                  bool pack) {
    if (height < 2 || height > 256 || width < 2 || width > 256 || height % 2 || width % 2 ||
        input.size() != static_cast<std::size_t>(height) * width * 16)
        throw std::invalid_argument("invalid LongCat latent geometry");
    std::vector<float> output(input.size());
    for (int row = 0; row < height; ++row)
        for (int col = 0; col < width; ++col)
            for (int channel = 0; channel < 16; ++channel) {
                const auto pixel = (channel * height + row) * width + col;
                const auto patch = ((row / 2) * (width / 2) + col / 2) * 64;
                const auto packed = patch + channel * 4 + (row % 2) * 2 + col % 2;
                if (pack)
                    output[packed] = input[pixel];
                else
                    output[pixel] = input[packed];
            }
    return output;
}

} // namespace

std::vector<float> pack_latents(const std::vector<float>& latent, int height, int width) {
    return convert_layout(latent, height, width, true);
}

std::vector<float> unpack_latents(const std::vector<float>& packed, int height, int width) {
    return convert_layout(packed, height, width, false);
}

float guided_velocity(float positive, float negative, float guidance) {
    const auto round_wide = [](double value) {
        constexpr auto limit = std::numeric_limits<float>::max();
        if (std::abs(value) > limit)
            return std::signbit(value) ? -std::numeric_limits<float>::infinity()
                                       : std::numeric_limits<float>::infinity();
        return round_bf16(static_cast<float>(value));
    };
    const auto update = static_cast<double>(positive) - static_cast<double>(negative);
    const auto difference = round_wide(update);
    const auto scaled = round_wide(static_cast<double>(difference) * guidance);
    const auto guided = round_wide(static_cast<double>(negative) + scaled);
    if (std::isfinite(guided))
        return guided;
    // Recover a finite result when a reference intermediate exceeds BF16 range.
    return round_wide(
        std::fma(update, static_cast<double>(guidance), static_cast<double>(negative)));
}

float euler_step(float input, float velocity, float sigma, float next_sigma) {
    // Euler integration uses FP32 and rounds the result to the model dtype.
    return round_bf16(input + (next_sigma - sigma) * velocity);
}

} // namespace trtmc::longcat_image

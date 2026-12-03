/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/joyimage/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace trtmc::joyimage {
namespace {

double shifted(double sigma, double factor) {
    const auto numerator = factor * sigma;
    return numerator / ((1.0 - sigma) + numerator);
}

double uniform(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    auto z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return (static_cast<double>(z >> 12) + 0.5) * 0x1.0p-52;
}

} // namespace

std::vector<float> flow_sigmas(int steps, int train_steps, double shift) {
    if (steps < 1 || steps > train_steps || train_steps < 2 || !std::isfinite(shift) || shift <= 0)
        throw std::invalid_argument("invalid JoyImage FlowMatch schedule");
    // The scheduler's constructor stores the first shifted training sigma in
    // float32. set_timesteps spaces its inputs down to this value, then shifts again.
    const double min_sigma = static_cast<float>(shifted(1.0 / train_steps, shift));
    std::vector<float> result(static_cast<std::size_t>(steps) + 1, 0.0F);
    const auto intervals = static_cast<double>(std::max(1, steps - 1));
    for (int i = 0; i < steps; ++i) {
        const auto fraction = static_cast<double>(i) / intervals;
        const auto sigma = (1.0 - fraction) + min_sigma * fraction;
        result[static_cast<std::size_t>(i)] = static_cast<float>(shifted(sigma, shift));
        const auto stored = result[static_cast<std::size_t>(i)];
        if (i == 0 ? stored != 1.0F
                   : !(stored > 0 && stored < result[static_cast<std::size_t>(i - 1)]))
            throw std::invalid_argument("JoyImage FlowMatch sigmas must decrease from one to zero");
    }
    return result;
}

float bf16(float value) {
    if (!std::isfinite(value))
        return value;
    std::uint32_t bits;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    bits &= 0xffff0000U;
    std::memcpy(&value, &bits, sizeof(bits));
    return value;
}

std::vector<float> gaussian(std::size_t count, std::uint64_t seed) {
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; i += 2) {
        const auto magnitude = std::sqrt(-2.0 * std::log(uniform(seed)));
        const auto angle = 6.283185307179586476925286766559 * uniform(seed);
        values[i] = static_cast<float>(magnitude * std::cos(angle));
        if (i + 1 < count)
            values[i + 1] = static_cast<float>(magnitude * std::sin(angle));
    }
    return values;
}

void guide(std::vector<float>& conditional, const std::vector<float>& unconditional,
           std::size_t spatial, double scale) {
    if (spatial == 0 || conditional.size() % spatial ||
        conditional.size() != unconditional.size() || !std::isfinite(scale) || scale < 1.0 ||
        scale > 0x1.fffffep127)
        throw std::invalid_argument("invalid JoyImage guidance inputs");
    const auto channels = conditional.size() / spatial;
    std::vector<double> combined(channels);
    // Rescale each CHW pixel using its channel-vector norm. Wide accumulation
    // also avoids squaring large BF16 values in BF16 or FP32.
    for (std::size_t pixel = 0; pixel < spatial; ++pixel) {
        double cond_square = 0.0;
        double mix_square = 0.0;
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const auto i = channel * spatial + pixel;
            const double a = conditional[i];
            const double b = unconditional[i];
            const double mix = std::fma(scale, a - b, b);
            combined[channel] = mix;
            cond_square += a * a;
            mix_square += mix * mix;
        }
        const double factor = std::sqrt(cond_square) / std::max(std::sqrt(mix_square), 1.0e-6);
        for (std::size_t channel = 0; channel < channels; ++channel) {
            conditional[channel * spatial + pixel] =
                bf16(static_cast<float>(combined[channel] * factor));
        }
    }
}

void euler(std::vector<float>& latents, const std::vector<float>& velocity, float sigma,
           float next_sigma) {
    if (latents.size() != velocity.size())
        throw std::invalid_argument("JoyImage Euler step requires matching tensors");
    const auto dt = next_sigma - sigma;
    for (std::size_t i = 0; i < latents.size(); ++i)
        latents[i] = bf16(std::fma(dt, velocity[i], latents[i]));
}

} // namespace trtmc::joyimage

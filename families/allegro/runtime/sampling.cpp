/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/allegro/runtime/sampling.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace trtmc::allegro {
namespace {

constexpr int kTrainSteps = 1000;

const std::array<float, kTrainSteps>& training_sigmas() {
    static const auto sigmas = [] {
        std::array<float, kTrainSteps> values{};
        constexpr float first = 0.0001F, last = 0.02F;
        constexpr float spacing = (last - first) / static_cast<float>(kTrainSteps - 1);
        double product = 1.0;
        for (int i = 0; i < kTrainSteps; ++i) {
            const float beta =
                i < kTrainSteps / 2 ? first + spacing * i : last - spacing * (kTrainSteps - 1 - i);
            product *= 1.0F - beta;
            const float alpha = static_cast<float>(product);
            values[i] = std::sqrt((1.0F - alpha) / alpha);
        }
        return values;
    }();
    return sigmas;
}

} // namespace

std::vector<EulerStep> euler_schedule(int count) {
    if (count < 1 || count > kTrainSteps)
        throw std::invalid_argument("Allegro inference steps must be in [1, 1000]");
    const auto& training = training_sigmas();
    std::vector<EulerStep> steps(count);
    for (int i = 0; i < count; ++i) {
        const double position = count == 1 ? 0.0
                                           : static_cast<double>(count - 1 - i) *
                                                 (kTrainSteps - 1) / static_cast<double>(count - 1);
        const float time = static_cast<float>(position);
        const auto lower = static_cast<int>(time);
        const double fraction = static_cast<double>(time) - lower;
        const double sigma = lower == kTrainSteps - 1 ? training.back()
                                                      : (1 - fraction) * training[lower] +
                                                            fraction * training[lower + 1];
        steps[i].timestep = time;
        steps[i].sigma = static_cast<float>(sigma);
    }
    for (int i = 0; i < count; ++i) {
        const double from = steps[i].sigma;
        const double to = i + 1 == count ? 0.0 : steps[i + 1].sigma;
        const double ratio = to / from;
        steps[i].sigma_up = static_cast<float>(to * std::sqrt((1.0 - ratio) * (1.0 + ratio)));
        steps[i].sigma_down = static_cast<float>(to * ratio);
    }
    return steps;
}

std::array<float, 256> timestep_embedding(float timestep) {
    std::array<float, 256> output{};
    for (int i = 0; i < 128; ++i) {
        const float angle = timestep * std::exp(-std::log(10000.0F) * i / 128.0F);
        output[i] = std::cos(angle);
        output[128 + i] = std::sin(angle);
    }
    return output;
}

float euler_update(float sample, float epsilon, float noise, const EulerStep& step) {
    // With epsilon prediction the ODE derivative is epsilon. Keeping it directly avoids
    // both the cancellation in (sample - predicted_original) and intermediate overflow.
    const double dt = static_cast<double>(step.sigma_down) - step.sigma;
    return static_cast<float>(static_cast<double>(sample) + dt * epsilon +
                              static_cast<double>(noise) * step.sigma_up);
}

float round_to_bf16(float value) noexcept {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if (std::isnan(value))
        bits |= 0x00400000U;
    else if (std::isfinite(value))
        bits += 0x7FFFU + ((bits >> 16) & 1U);
    bits &= 0xFFFF0000U;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float blend_weight(int offset, int tile_index, int tile_count, int tile_size,
                   int overlap) noexcept {
    if (tile_index > 0 && offset < overlap)
        return static_cast<float>(offset) / static_cast<float>(overlap);
    if (tile_index + 1 < tile_count && offset >= tile_size - overlap)
        return 1.0F -
               static_cast<float>(offset - (tile_size - overlap)) / static_cast<float>(overlap);
    return 1.0F;
}

} // namespace trtmc::allegro

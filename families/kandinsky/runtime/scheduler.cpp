/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/scheduler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::kandinsky {
namespace {
constexpr int kTrainingSteps = 1000;

int nearest_even(double value) {
    const auto lower = static_cast<int>(std::floor(value));
    const double fraction = value - lower;
    return lower + static_cast<int>(fraction > 0.5 || (fraction == 0.5 && (lower & 1)));
}

float checked_sample(double value) {
    constexpr double limit = std::numeric_limits<float>::max();
    if (!std::isfinite(value) || std::abs(value) > limit)
        throw std::overflow_error("Kandinsky sampling result is outside the finite FP32 range");
    return static_cast<float>(value);
}
} // namespace

std::vector<int> prior_timesteps(int count) {
    if (count < 2 || count > kTrainingSteps)
        throw std::invalid_argument("Kandinsky prior step count must be in [2, 1000]");
    std::vector<int> result;
    result.reserve(static_cast<std::size_t>(count));
    // Diffusers rounds the product of each index and the binary64 ratio.
    const double ratio = static_cast<double>(kTrainingSteps - 1) / (count - 1);
    for (int index = count - 1; index >= 0; --index)
        result.push_back(nearest_even(index * ratio));
    return result;
}

std::vector<int> decoder_timesteps(int count) {
    if (count < 1 || count >= kTrainingSteps)
        throw std::invalid_argument("Kandinsky decoder step count must be in [1, 999]");
    std::vector<int> result;
    result.reserve(static_cast<std::size_t>(count));
    for (int index = count - 1; index >= 0; --index)
        result.push_back(index * (kTrainingSteps / count) + 1);
    return result;
}

float guided_prediction(float negative, float positive, float guidance) {
    const auto difference = static_cast<double>(positive) - static_cast<double>(negative);
    return checked_sample(static_cast<double>(negative) + guidance * difference);
}

float prior_step(float sample, float prediction, float noise, double alpha, double previous) {
    const double beta = (previous - alpha) / previous;
    const double ratio = (1.0 - previous) / (1.0 - alpha);
    const double orig = std::clamp(static_cast<double>(prediction), -10.0, 10.0);
    const double mean = std::sqrt(previous) * beta / (1.0 - alpha) * orig +
                        std::sqrt(alpha / previous) * ratio * sample;
    return checked_sample(mean + std::sqrt(ratio * beta) * noise);
}

float decoder_step(float sample, float epsilon, double alpha, double previous) {
    const double original = (sample - std::sqrt(1.0 - alpha) * epsilon) / std::sqrt(alpha);
    return checked_sample(std::sqrt(previous) * original + std::sqrt(1.0 - previous) * epsilon);
}

double Noise::uniform_open() {
    auto key = (state_ += UINT64_C(0x9e3779b97f4a7c15));
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    key ^= key >> 31;
    return (static_cast<double>(key >> 12) + 0.5) * 0x1p-52;
}

float Noise::next() {
    if (have_spare_) {
        have_spare_ = false;
        return static_cast<float>(spare_);
    }
    constexpr double kTau = 6.283185307179586476925286766559;
    const double radius = std::sqrt(-2.0 * std::log(uniform_open()));
    const double angle = kTau * uniform_open();
    spare_ = radius * std::sin(angle);
    have_spare_ = true;
    return static_cast<float>(radius * std::cos(angle));
}

std::vector<float> Noise::generate(std::size_t count) {
    std::vector<float> result(count);
    std::generate(result.begin(), result.end(), [this] { return next(); });
    return result;
}

} // namespace trtmc::kandinsky

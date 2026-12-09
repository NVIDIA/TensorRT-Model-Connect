/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/scheduler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::kandinsky {
namespace {
constexpr int kTrainingSteps = 1000;

int nearest_even(int numerator, int denominator) {
    const int quotient = numerator / denominator;
    const int twice_remainder = 2 * (numerator % denominator);
    const bool adjust =
        twice_remainder > denominator || (twice_remainder == denominator && (quotient & 1));
    return quotient + static_cast<int>(adjust);
}
} // namespace

std::vector<int> prior_timesteps(int count) {
    if (count < 2 || count > kTrainingSteps)
        throw std::invalid_argument("Kandinsky prior step count must be in [2, 1000]");
    std::vector<int> result;
    result.reserve(static_cast<std::size_t>(count));
    for (int index = count - 1; index >= 0; --index)
        result.push_back(nearest_even(index * (kTrainingSteps - 1), count - 1));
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
    return static_cast<float>(static_cast<double>(negative) + guidance * difference);
}

float prior_step(float sample, float prediction, float noise, double alpha, double previous) {
    const double beta = (previous - alpha) / previous;
    const double ratio = (1.0 - previous) / (1.0 - alpha);
    const double orig = std::clamp(static_cast<double>(prediction), -10.0, 10.0);
    const double mean = std::sqrt(previous) * beta / (1.0 - alpha) * orig +
                        std::sqrt(alpha / previous) * ratio * sample;
    return static_cast<float>(mean + std::sqrt(ratio * beta) * noise);
}

float decoder_step(float sample, float epsilon, double alpha, double previous) {
    const double original = (sample - std::sqrt(1.0 - alpha) * epsilon) / std::sqrt(alpha);
    return static_cast<float>(std::sqrt(previous) * original + std::sqrt(1.0 - previous) * epsilon);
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

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::time_series_transformer {

inline constexpr int kContext = 24;
inline constexpr int kHorizon = 24;
inline constexpr int kPast = 61;
inline constexpr int kHidden = 26;
inline constexpr int kTimeFeatures = 2;
inline constexpr int kCategories = 366;
inline constexpr std::array kLags{1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 23, 24, 25, 35, 36, 37};
inline constexpr int kNumericFeatures = static_cast<int>(kLags.size()) + 3 + kTimeFeatures;

using History = std::array<float, kPast>;
using ObservationMask = std::array<float, kPast>;

struct NormalizedHistory {
    History values;
    double scale;
};

inline float checked_float(double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        throw std::overflow_error("time series forecast value exceeds FP32 range");
    return static_cast<float>(value);
}

inline NormalizedHistory normalize(const History& history, const ObservationMask& observed) {
    double sum = 0;
    int count = 0;
    for (int i = kPast - kContext; i < kPast; ++i) {
        if (observed[i] == 1.F) {
            sum += std::abs(static_cast<double>(history[i]));
            ++count;
        }
    }
    NormalizedHistory result{};
    result.scale = std::max(sum / std::max(count, 1), 1e-10);
    std::transform(history.begin(), history.end(), result.values.begin(),
                   [&](float value) { return checked_float(value / result.scale); });
    return result;
}

} // namespace trtmc::time_series_transformer

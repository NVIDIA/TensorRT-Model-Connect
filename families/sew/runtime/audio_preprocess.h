/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/runtime/span.h"

#include <cmath>
#include <stdexcept>
#include <vector>
namespace trtmc::sew {
inline std::vector<float> normalize(Span<const float> samples) {
    if (samples.empty())
        throw std::invalid_argument("sew requires PCM samples");
    double mean = 0;
    for (const auto value : samples) {
        if (!std::isfinite(value))
            throw std::invalid_argument("sew PCM must be finite");
        mean += value;
    }
    mean /= samples.size();
    double variance = 0;
    for (const auto value : samples) {
        const double centered = value - mean;
        variance += centered * centered;
    }
    variance /= samples.size();
    const double scale = 1 / std::sqrt(variance + 1e-7);
    std::vector<float> result;
    result.reserve(samples.size());
    for (const auto value : samples)
        result.push_back(static_cast<float>((value - mean) * scale));
    return result;
}
} // namespace trtmc::sew

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace trtmc::bridgetower {

// Promotes each element to double and scales by max_abs before squaring so finite float32
// vectors at extreme magnitudes never overflow or underflow the L2 norm.
inline std::vector<float> l2_normalize_fp64(const float* data, std::size_t count) {
    if (data == nullptr || count == 0) {
        throw std::runtime_error("bridgetower cannot normalize an empty embedding");
    }
    std::vector<float> values(count);
    std::memcpy(values.data(), data, count * sizeof(float));
    double max_abs = 0.0;
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("bridgetower produced a non-finite embedding");
        }
        max_abs = std::max(max_abs, std::abs(static_cast<double>(value)));
    }
    if (!std::isfinite(max_abs) || max_abs <= 0.0) {
        throw std::runtime_error("bridgetower produced a zero-norm embedding");
    }
    double scaled_sum_sq = 0.0;
    for (const float value : values) {
        const double scaled = static_cast<double>(value) / max_abs;
        scaled_sum_sq += scaled * scaled;
    }
    const double norm = max_abs * std::sqrt(scaled_sum_sq);
    if (!std::isfinite(norm) || norm <= 0.0) {
        throw std::runtime_error("bridgetower produced an invalid embedding norm");
    }
    for (float& value : values) {
        value = static_cast<float>(static_cast<double>(value) / norm);
    }
    return values;
}

} // namespace trtmc::bridgetower

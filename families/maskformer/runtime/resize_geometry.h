/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace trtmc::maskformer {

inline bool resize_horizontal_first(std::int32_t height, std::int32_t width,
                                    std::int32_t out_height, std::int32_t out_width) {
    const auto height_reduction = static_cast<std::int64_t>(height) - out_height;
    const auto width_reduction = static_cast<std::int64_t>(width) - out_width;
    return height_reduction <= 0 || height_reduction <= 2 * width_reduction;
}

inline std::int32_t maximum_bilinear_taps(std::int32_t input, double support) {
    return static_cast<std::int32_t>(std::min<double>(input, 2.0 * std::ceil(support) + 1.0));
}

inline std::pair<std::int32_t, std::int32_t> bilinear_tap_bounds(std::int32_t input, double center,
                                                                 double support) {
    const auto bound = [input](double value) {
        return static_cast<std::int32_t>(std::clamp(value, 0.0, static_cast<double>(input)));
    };
    return {bound(center - support + 0.5), bound(center + support + 0.5)};
}

inline std::pair<std::int32_t, float> bilinear_sample(std::int32_t input, float source) {
    const double position = std::clamp<double>(source, 0.0, input - 1);
    const auto low = static_cast<std::int32_t>(position);
    return {low, static_cast<float>(position - low)};
}

} // namespace trtmc::maskformer

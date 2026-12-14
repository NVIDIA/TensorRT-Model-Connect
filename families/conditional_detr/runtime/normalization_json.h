/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

namespace trtmc::conditional_detr {

inline std::vector<float> normalization_channels(const nlohmann::json& values) {
    if (!values.is_array() || values.size() != 3)
        throw std::invalid_argument(
            "Conditional DETR normalization requires three numeric channels");

    std::vector<float> result;
    result.reserve(3);
    constexpr auto limit = std::numeric_limits<float>::max();
    for (const auto& value : values) {
        if (!value.is_number())
            throw std::invalid_argument("Conditional DETR normalization channel must be numeric");
        const double channel = value.get<double>();
        if (!std::isfinite(channel) || channel < -limit || channel > limit)
            throw std::invalid_argument(
                "Conditional DETR normalization channel exceeds float32 range");
        result.push_back(static_cast<float>(channel));
    }
    return result;
}

} // namespace trtmc::conditional_detr

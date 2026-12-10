/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::hunyuan_image {

template <class Int = std::int64_t>
Int nonnegative_integer(const nlohmann::json& value, const char* field) {
    if (value.is_number_integer() &&
        (value.is_number_unsigned() || value.get<std::int64_t>() >= 0)) {
        const auto n = value.get<std::uint64_t>();
        if (n <= static_cast<std::uint64_t>(std::numeric_limits<Int>::max()))
            return static_cast<Int>(n);
    }
    throw std::invalid_argument(std::string("Expected a nonnegative integer for ") + field);
}

inline float finite_float(const nlohmann::json& value, const char* field) {
    if (value.is_number()) {
        const auto v = value.get<double>();
        if (std::isfinite(v) && std::abs(v) <= std::numeric_limits<float>::max())
            return static_cast<float>(v);
    }
    throw std::invalid_argument(std::string("Expected a finite float for ") + field);
}

} // namespace trtmc::hunyuan_image

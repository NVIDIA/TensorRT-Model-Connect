/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::nystromformer {

inline int bundle_integer(const nlohmann::json& value, const char* field, int min, int max) {
    if (value.is_number_unsigned() &&
        value.get<std::uint64_t>() <= static_cast<std::uint64_t>(max)) {
        const auto integer = value.get<int>();
        if (integer >= min)
            return integer;
    } else if (value.is_number_integer() && !value.is_number_unsigned()) {
        const auto integer = value.get<std::int64_t>();
        if (integer >= min && integer <= max)
            return static_cast<int>(integer);
    }
    throw std::runtime_error(std::string("invalid nystromformer bundle integer: ") + field);
}

} // namespace trtmc::nystromformer

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::flux {
inline std::int32_t profile_int(const nlohmann::json& value, const char* key) {
    if (!value.is_number_integer() ||
        (value.is_number_unsigned()
             ? value.get<std::uint64_t>() > INT32_MAX
             : (value.get<std::int64_t>() < INT32_MIN || value.get<std::int64_t>() > INT32_MAX)))
        throw std::runtime_error(std::string("FLUX expected int32 profile value for ") + key);
    return value.get<std::int32_t>();
}
} // namespace trtmc::flux

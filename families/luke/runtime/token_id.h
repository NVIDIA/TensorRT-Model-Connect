/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::luke {

inline int32_t checked_token_id(const nlohmann::json& value, uint64_t limit, const char* error) {
    if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() < 0))
        throw std::runtime_error(error);
    const auto id = value.get<uint64_t>();
    if (id >= limit || id > INT32_MAX)
        throw std::runtime_error(error);
    return static_cast<int32_t>(id);
}

} // namespace trtmc::luke

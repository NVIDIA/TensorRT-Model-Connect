/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::hunyuan {
// JSON integer conversion can narrow wide or unsigned values. Check the source
// representation before constructing the int32 geometry used by the engines.
inline std::int32_t checked_int32(const nlohmann::json& value, const char* name) {
    if (value.is_number_integer()) {
        if (value.is_number_unsigned()) {
            const auto n = value.get<std::uint64_t>();
            if (n <= INT32_MAX)
                return static_cast<std::int32_t>(n);
        } else {
            const auto n = value.get<std::int64_t>();
            if (n >= INT32_MIN && n <= INT32_MAX)
                return static_cast<std::int32_t>(n);
        }
    }
    throw std::runtime_error(std::string("Hunyuan requires an int32 metadata field: ") + name);
}
inline std::int32_t metadata_int32(const nlohmann::json& object, const char* name) {
    return checked_int32(object.at(name), name);
}
} // namespace trtmc::hunyuan

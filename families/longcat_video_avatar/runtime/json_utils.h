/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace trtmc::longcat_video_avatar {

nlohmann::json parse_strict_json(std::string_view raw, const char* label);

std::int32_t require_i32(const nlohmann::json& obj, const char* key, std::int32_t min_val,
                         std::int32_t max_val);

double require_f64(const nlohmann::json& obj, const char* key, double min_val, double max_val);

std::string require_string(const nlohmann::json& obj, const char* key);

} // namespace trtmc::longcat_video_avatar

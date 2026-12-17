/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string_view>

namespace trtmc::kandinsky6 {

// Parse JSON rejecting raw NUL bytes and duplicate object keys.
nlohmann::json parse_strict_json(std::string_view payload, const char* label);

std::int32_t require_i32(const nlohmann::json& obj, const char* key, std::int32_t min_val,
                         std::int32_t max_val);
bool require_bool(const nlohmann::json& obj, const char* key);
double require_finite_f64(const nlohmann::json& obj, const char* key, bool positive = false);

std::uint16_t float_to_bf16(float value) noexcept;
float bf16_to_float(std::uint16_t bits) noexcept;

} // namespace trtmc::kandinsky6

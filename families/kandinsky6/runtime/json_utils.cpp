/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky6/runtime/json_utils.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::kandinsky6 {
namespace {

struct UniqueKeySax : nlohmann::json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    bool duplicate{false};
    bool parse_err{false};

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t val, const string_t&) override {
        if (!std::isfinite(val)) {
            parse_err = true;
            return false;
        }
        return true;
    }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        scopes.emplace_back();
        return true;
    }
    bool key(string_t& val) override {
        if (!scopes.empty() && !scopes.back().insert(val).second) {
            duplicate = true;
            return false;
        }
        return true;
    }
    bool end_object() override {
        if (!scopes.empty())
            scopes.pop_back();
        return true;
    }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception&) override {
        parse_err = true;
        return false;
    }
};

} // namespace

nlohmann::json parse_strict_json(std::string_view payload, const char* label) {
    if (payload.empty())
        throw std::invalid_argument(std::string("Empty JSON in ") + label);
    if (payload.find('\0') != std::string_view::npos)
        throw std::invalid_argument(std::string("Raw NUL byte in ") + label);
    UniqueKeySax sax;
    nlohmann::json::sax_parse(payload.begin(), payload.end(), &sax);
    if (sax.duplicate)
        throw std::invalid_argument(std::string("Duplicate JSON key in ") + label);
    if (sax.parse_err)
        throw std::invalid_argument(std::string("Malformed JSON in ") + label);
    return nlohmann::json::parse(payload.begin(), payload.end());
}

std::int32_t require_i32(const nlohmann::json& obj, const char* key, std::int32_t min_val,
                         std::int32_t max_val) {
    if (!obj.contains(key))
        throw std::invalid_argument(std::string("Missing integer field: ") + key);
    const auto& val = obj.at(key);
    if (val.is_boolean() || !val.is_number_integer())
        throw std::invalid_argument(std::string("Field is not an integer: ") + key);
    if (val.is_number_unsigned()) {
        const auto u = val.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
            throw std::invalid_argument(std::string("Integer field overflows int32: ") + key);
        const auto s = static_cast<std::int32_t>(u);
        if (s < min_val || s > max_val)
            throw std::invalid_argument(std::string("Integer field out of range: ") + key);
        return s;
    }
    const auto s64 = val.get<std::int64_t>();
    if (s64 < min_val || s64 > max_val)
        throw std::invalid_argument(std::string("Integer field out of range: ") + key);
    return static_cast<std::int32_t>(s64);
}

bool require_bool(const nlohmann::json& obj, const char* key) {
    if (!obj.contains(key) || !obj.at(key).is_boolean())
        throw std::invalid_argument(std::string("Field is not a boolean: ") + key);
    return obj.at(key).get<bool>();
}

double require_finite_f64(const nlohmann::json& obj, const char* key, bool positive) {
    if (!obj.contains(key) || obj.at(key).is_boolean() || !obj.at(key).is_number())
        throw std::invalid_argument(std::string("Field is not a number: ") + key);
    const double v = obj.at(key).get<double>();
    constexpr double kF32Max = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(v) || v < -kF32Max || v > kF32Max)
        throw std::invalid_argument(std::string("Field is non-finite in float32: ") + key);
    const float f32 = static_cast<float>(v);
    if (!std::isfinite(f32))
        throw std::invalid_argument(std::string("Field is non-finite in float32: ") + key);
    if (positive && !(v > 0.0 && f32 > 0.0F))
        throw std::invalid_argument(std::string("Field must be positive: ") + key);
    return v;
}

std::uint16_t float_to_bf16(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    const std::uint32_t rounding_bias = 0x00007FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

float bf16_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float value = 0.0F;
    std::memcpy(&value, &u, sizeof(value));
    return value;
}

} // namespace trtmc::kandinsky6

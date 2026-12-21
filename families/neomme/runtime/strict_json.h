/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace trtmc::neomme {

struct DuplicateKeySax final : nlohmann::json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    std::string duplicate_key;

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        scopes.emplace_back();
        return true;
    }
    bool key(string_t& k) override {
        if (!scopes.empty() && !scopes.back().insert(k).second) {
            duplicate_key = k;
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
        return false;
    }
};

inline nlohmann::json parse_strict_json_object(const char* data, std::size_t size,
                                               const char* label) {
    if (data == nullptr || size == 0)
        throw std::runtime_error(std::string(label) + " is empty");
    if (std::memchr(data, '\0', size) != nullptr)
        throw std::runtime_error(std::string(label) + " contains raw NUL bytes");
    DuplicateKeySax sax;
    if (!nlohmann::json::sax_parse(data, data + size, &sax)) {
        if (!sax.duplicate_key.empty()) {
            throw std::runtime_error(std::string(label) +
                                     " contains duplicate JSON key: " + sax.duplicate_key);
        }
        throw std::runtime_error(std::string(label) + " is not valid JSON");
    }
    auto parsed = nlohmann::json::parse(data, data + size);
    if (!parsed.is_object())
        throw std::runtime_error(std::string(label) + " root must be a JSON object");
    return parsed;
}

inline std::int32_t require_json_int32(const nlohmann::json& obj, const char* key,
                                       std::int32_t min_val, std::int32_t max_val,
                                       const char* label) {
    if (!obj.contains(key))
        throw std::runtime_error(std::string(label) + " missing integer field " + key);
    const auto& v = obj.at(key);
    if (v.is_boolean() || !v.is_number_integer())
        throw std::runtime_error(std::string(label) + " field " + key + " must be an integer");
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(max_val) ||
            (min_val > 0 && u < static_cast<std::uint64_t>(min_val))) {
            throw std::runtime_error(std::string(label) + " field " + key + " is out of range");
        }
        return static_cast<std::int32_t>(u);
    }
    const auto s = v.get<std::int64_t>();
    if (s < min_val || s > max_val)
        throw std::runtime_error(std::string(label) + " field " + key + " is out of range");
    return static_cast<std::int32_t>(s);
}

inline std::optional<std::int32_t>
optional_json_int32_or_null(const nlohmann::json& obj, const char* key, std::int32_t min_val,
                            std::int32_t max_val, const char* label) {
    if (!obj.contains(key) || obj.at(key).is_null())
        return std::nullopt;
    return require_json_int32(obj, key, min_val, max_val, label);
}

inline bool require_json_bool(const nlohmann::json& obj, const char* key, const char* label) {
    if (!obj.contains(key) || !obj.at(key).is_boolean())
        throw std::runtime_error(std::string(label) + " field " + key + " must be a boolean");
    return obj.at(key).get<bool>();
}

inline std::string require_json_string(const nlohmann::json& obj, const char* key,
                                       const char* label, bool allow_empty = false) {
    if (!obj.contains(key) || !obj.at(key).is_string())
        throw std::runtime_error(std::string(label) + " field " + key + " must be a string");
    auto s = obj.at(key).get<std::string>();
    if (!allow_empty && s.empty())
        throw std::runtime_error(std::string(label) + " field " + key + " must be non-empty");
    return s;
}

inline double require_json_finite_double(const nlohmann::json& obj, const char* key,
                                         const char* label) {
    if (!obj.contains(key) || obj.at(key).is_boolean() || !obj.at(key).is_number())
        throw std::runtime_error(std::string(label) + " field " + key + " must be a number");
    const double d = obj.at(key).get<double>();
    if (!std::isfinite(d))
        throw std::runtime_error(std::string(label) + " field " + key + " must be finite");
    return d;
}

} // namespace trtmc::neomme

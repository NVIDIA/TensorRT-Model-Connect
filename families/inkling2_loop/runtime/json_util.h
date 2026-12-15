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
#include <string_view>
#include <unordered_set>
#include <vector>

namespace trtmc::inkling2_loop {

inline nlohmann::json parse_json_strict(std::string_view text) {
    if (text.find('\0') != std::string_view::npos)
        throw std::invalid_argument("Embedded NUL byte in Inkling2-Loop JSON");
    struct Scope {
        bool is_object{false};
        std::unordered_set<std::string> keys{};
    };
    std::vector<Scope> stack;
    bool duplicate = false;
    std::string dup_key;
    auto callback = [&](int /*depth*/, nlohmann::json::parse_event_t event,
                        nlohmann::json& parsed) -> bool {
        switch (event) {
        case nlohmann::json::parse_event_t::object_start:
            stack.push_back(Scope{true, {}});
            break;
        case nlohmann::json::parse_event_t::object_end:
            if (!stack.empty())
                stack.pop_back();
            break;
        case nlohmann::json::parse_event_t::array_start:
            stack.push_back(Scope{false, {}});
            break;
        case nlohmann::json::parse_event_t::array_end:
            if (!stack.empty())
                stack.pop_back();
            break;
        case nlohmann::json::parse_event_t::key:
            if (!stack.empty() && stack.back().is_object) {
                const auto key = parsed.get<std::string>();
                if (!stack.back().keys.insert(key).second) {
                    duplicate = true;
                    dup_key = key;
                    return false;
                }
            }
            break;
        default:
            break;
        }
        return true;
    };
    auto doc = nlohmann::json::parse(text.begin(), text.end(), callback, true, false);
    if (duplicate)
        throw std::invalid_argument("Duplicate JSON key in Inkling2-Loop metadata: " + dup_key);
    return doc;
}

inline std::int64_t require_int64(const nlohmann::json& obj, const char* name, std::int64_t low,
                                  std::int64_t high) {
    if (!obj.is_object() || !obj.contains(name))
        throw std::invalid_argument(std::string("Missing Inkling2-Loop integer field: ") + name);
    const auto& v = obj.at(name);
    if (!v.is_number_integer())
        throw std::invalid_argument(std::string("Inkling2-Loop field must be an integer: ") + name);
    std::int64_t out = 0;
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            throw std::invalid_argument(
                std::string("Inkling2-Loop integer field overflows int64: ") + name);
        out = static_cast<std::int64_t>(u);
    } else {
        out = v.get<std::int64_t>();
    }
    if (out < low || out > high)
        throw std::invalid_argument(std::string("Inkling2-Loop integer field out of range: ") +
                                    name);
    return out;
}

inline std::int32_t require_int32(const nlohmann::json& obj, const char* name, std::int32_t low,
                                  std::int32_t high) {
    return static_cast<std::int32_t>(require_int64(obj, name, low, high));
}

inline double require_finite_double(const nlohmann::json& obj, const char* name) {
    if (!obj.is_object() || !obj.contains(name))
        throw std::invalid_argument(std::string("Missing Inkling2-Loop numeric field: ") + name);
    const auto& v = obj.at(name);
    if (!v.is_number())
        throw std::invalid_argument(std::string("Inkling2-Loop field must be numeric: ") + name);
    const double out = v.get<double>();
    if (!std::isfinite(out))
        throw std::invalid_argument(std::string("Inkling2-Loop field must be finite: ") + name);
    return out;
}

inline float narrow_finite_float(double d, const char* name) {
    if (!std::isfinite(d) || std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max()))
        throw std::invalid_argument(std::string("Inkling2-Loop field overflows FP32: ") + name);
    return static_cast<float>(d);
}

inline float require_finite_float(const nlohmann::json& obj, const char* name) {
    return narrow_finite_float(require_finite_double(obj, name), name);
}

inline std::string require_string(const nlohmann::json& obj, const char* name) {
    if (!obj.is_object() || !obj.contains(name) || !obj.at(name).is_string())
        throw std::invalid_argument(std::string("Inkling2-Loop field must be a string: ") + name);
    return obj.at(name).get<std::string>();
}

} // namespace trtmc::inkling2_loop

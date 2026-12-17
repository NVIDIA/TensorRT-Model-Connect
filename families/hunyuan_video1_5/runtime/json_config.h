/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::hunyuan_video1_5 {

namespace detail {

class UniqueKeySax : public nlohmann::json_sax<nlohmann::json> {
  public:
    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }

    bool start_object(std::size_t) override {
        stack_.emplace_back();
        return true;
    }

    bool key(string_t& val) override {
        if (stack_.empty() || !stack_.back().insert(val).second) {
            duplicate_key_ = val;
            return false;
        }
        return true;
    }

    bool end_object() override {
        if (stack_.empty())
            return false;
        stack_.pop_back();
        return true;
    }

    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override {
        return false;
    }

    const std::string& duplicate_key() const noexcept { return duplicate_key_; }

  private:
    std::vector<std::unordered_set<std::string>> stack_;
    std::string duplicate_key_;
};

} // namespace detail

inline nlohmann::json parse_json_bytes(const std::vector<char>& bytes, const char* name) {
    if (std::find(bytes.begin(), bytes.end(), '\0') != bytes.end())
        throw std::invalid_argument(std::string("HunyuanVideo 1.5 JSON contains raw NUL in ") +
                                    name);
    detail::UniqueKeySax sax;
    if (!nlohmann::json::sax_parse(bytes.begin(), bytes.end(), &sax,
                                   nlohmann::json::input_format_t::json, false)) {
        if (!sax.duplicate_key().empty())
            throw std::invalid_argument(std::string("Duplicate HunyuanVideo 1.5 JSON key '") +
                                        sax.duplicate_key() + "' in " + name);
        throw std::invalid_argument(std::string("Invalid HunyuanVideo 1.5 JSON syntax in ") + name);
    }
    auto parsed = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (!parsed.is_object())
        throw std::invalid_argument(std::string("HunyuanVideo 1.5 JSON must be an object in ") +
                                    name);
    return parsed;
}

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

} // namespace trtmc::hunyuan_video1_5

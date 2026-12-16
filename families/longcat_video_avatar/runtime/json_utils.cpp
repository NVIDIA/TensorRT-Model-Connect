/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/json_utils.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::longcat_video_avatar {
namespace {

class StrictJsonSax : public nlohmann::json_sax<nlohmann::json> {
  public:
    nlohmann::json result;
    std::string error_msg;

    bool null() override { return push_value(nullptr); }
    bool boolean(bool val) override { return push_value(val); }
    bool number_integer(number_integer_t val) override { return push_value(val); }
    bool number_unsigned(number_unsigned_t val) override { return push_value(val); }
    bool number_float(number_float_t val, const string_t&) override { return push_value(val); }
    bool string(string_t& val) override { return push_value(std::move(val)); }
    bool binary(binary_t& val) override { return push_value(std::move(val)); }

    bool start_object(std::size_t) override {
        nlohmann::json* slot = attach(nlohmann::json::object());
        if (slot == nullptr) {
            return false;
        }
        stack_.push_back(slot);
        return true;
    }

    bool key(string_t& val) override {
        if (stack_.empty() || !stack_.back()->is_object()) {
            error_msg = "Unexpected object key";
            return false;
        }
        if (stack_.back()->contains(val)) {
            error_msg = "Duplicate JSON object key: " + val;
            return false;
        }
        pending_key_ = std::move(val);
        has_pending_key_ = true;
        return true;
    }

    bool end_object() override {
        if (stack_.empty() || !stack_.back()->is_object()) {
            error_msg = "Unmatched end of JSON object";
            return false;
        }
        stack_.pop_back();
        return true;
    }

    bool start_array(std::size_t) override {
        nlohmann::json* slot = attach(nlohmann::json::array());
        if (slot == nullptr) {
            return false;
        }
        stack_.push_back(slot);
        return true;
    }

    bool end_array() override {
        if (stack_.empty() || !stack_.back()->is_array()) {
            error_msg = "Unmatched end of JSON array";
            return false;
        }
        stack_.pop_back();
        return true;
    }

    bool parse_error(std::size_t position, const std::string&,
                     const nlohmann::detail::exception& ex) override {
        error_msg = "parse error at byte " + std::to_string(position) + ": " + ex.what();
        return false;
    }

  private:
    nlohmann::json* attach(nlohmann::json value) {
        if (stack_.empty()) {
            if (has_root_) {
                error_msg = "Trailing tokens after root JSON value";
                return nullptr;
            }
            result = std::move(value);
            has_root_ = true;
            return &result;
        }
        nlohmann::json* parent = stack_.back();
        if (parent->is_object()) {
            if (!has_pending_key_) {
                error_msg = "Missing key for JSON object value";
                return nullptr;
            }
            has_pending_key_ = false;
            auto [it, inserted] = parent->emplace(std::move(pending_key_), std::move(value));
            if (!inserted) {
                error_msg = "Duplicate JSON object key";
                return nullptr;
            }
            return &(*it);
        }
        if (parent->is_array()) {
            parent->push_back(std::move(value));
            return &parent->back();
        }
        error_msg = "Unexpected JSON container state";
        return nullptr;
    }

    bool push_value(nlohmann::json value) { return attach(std::move(value)) != nullptr; }

    bool has_root_{false};
    bool has_pending_key_{false};
    std::string pending_key_;
    std::vector<nlohmann::json*> stack_;
};

} // namespace

nlohmann::json parse_strict_json(std::string_view raw, const char* label) {
    if (raw.empty()) {
        throw std::runtime_error(std::string("Empty JSON payload for ") + label);
    }
    if (raw.find('\0') != std::string_view::npos) {
        throw std::runtime_error(std::string("Raw NUL byte in JSON payload for ") + label);
    }
    StrictJsonSax sax;
    const bool ok = nlohmann::json::sax_parse(raw.begin(), raw.end(), &sax,
                                              nlohmann::json::input_format_t::json, true);
    if (!ok) {
        throw std::runtime_error(std::string("Invalid JSON in ") + label + ": " + sax.error_msg);
    }
    return std::move(sax.result);
}

std::int32_t require_i32(const nlohmann::json& obj, const char* key, std::int32_t min_val,
                         std::int32_t max_val) {
    if (!obj.contains(key) || obj.at(key).is_boolean() || !obj.at(key).is_number_integer()) {
        throw std::runtime_error(std::string("Missing or non-integer JSON field: ") + key);
    }
    const auto v = obj.at(key).get<std::int64_t>();
    if (v < static_cast<std::int64_t>(min_val) || v > static_cast<std::int64_t>(max_val)) {
        throw std::runtime_error(std::string("Out-of-range integer JSON field: ") + key);
    }
    return static_cast<std::int32_t>(v);
}

double require_f64(const nlohmann::json& obj, const char* key, double min_val, double max_val) {
    if (!obj.contains(key) || obj.at(key).is_boolean() || !obj.at(key).is_number()) {
        throw std::runtime_error(std::string("Missing or non-numeric JSON field: ") + key);
    }
    const double v = obj.at(key).get<double>();
    if (!std::isfinite(v) || v < min_val || v > max_val) {
        throw std::runtime_error(std::string("Out-of-range numeric JSON field: ") + key);
    }
    return v;
}

std::string require_string(const nlohmann::json& obj, const char* key) {
    if (!obj.contains(key) || !obj.at(key).is_string()) {
        throw std::runtime_error(std::string("Missing or non-string JSON field: ") + key);
    }
    return obj.at(key).get<std::string>();
}

} // namespace trtmc::longcat_video_avatar

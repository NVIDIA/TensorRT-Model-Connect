/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::app {
struct TimeFeatures {
    std::vector<float> values;
    std::int32_t rows{}, columns{};
    FloatMatrixView view() const {
        return {{values.data(), values.size()},
                static_cast<std::uint64_t>(rows),
                static_cast<std::uint64_t>(columns)};
    }
};

struct ConditionedSeries {
    std::vector<float> history, static_real;
    std::vector<std::uint8_t> observed;
    std::vector<std::int32_t> categories;
    TimeFeatures past, future;
    SeriesAndCovariatesToPointForecastRequest view() const {
        return {{{{history.data(), history.size()}, history.size(), 1},
                 {observed.data(), observed.size()}},
                past.view(),
                future.view(),
                {categories.data(), categories.size()},
                {static_real.data(), static_real.size()}};
    }
};

inline ConditionedSeries conditioned_series(const nlohmann::json& input) {
    using Json = nlohmann::json;
    if (!input.is_object())
        throw std::invalid_argument("conditioned forecast input must be an object");
    static const char* const names[] = {"past_values",
                                        "observed_mask",
                                        "past_time_features",
                                        "future_time_features",
                                        "static_categorical_features",
                                        "static_real_features"};
    for (const auto& field : input.items())
        if (std::find(std::begin(names), std::end(names), field.key()) == std::end(names))
            throw std::invalid_argument("unknown conditioned forecast input: " + field.key());
    const auto numbers = [](const Json& arr, const char* name) {
        if (!arr.is_array())
            throw std::invalid_argument(std::string(name) + " must be a numeric array");
        std::vector<float> values;
        values.reserve(arr.size());
        for (const auto& entry : arr) {
            if (!entry.is_number())
                throw std::invalid_argument(std::string(name) + " must contain only numbers");
            auto v = entry.get<float>();
            if (!std::isfinite(v))
                throw std::invalid_argument(std::string(name) + " must contain finite values");
            values.push_back(v);
        }
        return values;
    };
    const auto matrix = [&](const char* name) {
        const auto& rows = input.at(name);
        if (!rows.is_array() || rows.empty() || !rows[0].is_array() || rows[0].empty())
            throw std::invalid_argument(std::string(name) + " must be a nonempty matrix");
        const auto columns = rows[0].size();
        if (rows.size() > INT32_MAX || columns > INT32_MAX)
            throw std::invalid_argument(std::string(name) + " exceeds the supported dimensions");
        TimeFeatures data;
        data.rows = static_cast<std::int32_t>(rows.size());
        data.columns = static_cast<std::int32_t>(columns);
        for (const auto& row : rows) {
            if (!row.is_array() || row.size() != columns)
                throw std::invalid_argument(std::string(name) + " must be rectangular");
            auto values = numbers(row, name);
            data.values.insert(data.values.end(), values.begin(), values.end());
        }
        return data;
    };
    ConditionedSeries data;
    data.history = numbers(input.at("past_values"), "past_values");
    const auto mask = input.value("observed_mask", Json::array());
    if (data.history.empty() || !mask.is_array() ||
        (!mask.empty() && mask.size() != data.history.size()))
        throw std::invalid_argument(
            "conditioned forecast past values and mask have incompatible sizes");
    for (const auto& entry : mask) {
        if (!entry.is_number() || (entry != 0 && entry != 1))
            throw std::invalid_argument("observed_mask requires zero or one");
        data.observed.push_back(entry == 1 ? 1 : 0);
    }
    data.static_real =
        numbers(input.value("static_real_features", Json::array()), "static_real_features");
    const auto cats = input.value("static_categorical_features", Json::array());
    if (!cats.is_array())
        throw std::invalid_argument("static categorical features must be an array");
    for (const auto& v : cats) {
        if (!v.is_number_integer() ||
            (v.is_number_unsigned()
                 ? v.get<std::uint64_t>() > INT32_MAX
                 : v.get<std::int64_t>() < INT32_MIN || v.get<std::int64_t>() > INT32_MAX))
            throw std::invalid_argument("static categorical features must be int32 values");
        data.categories.push_back(v.get<std::int32_t>());
    }
    data.past = matrix("past_time_features");
    data.future = matrix("future_time_features");
    if (static_cast<std::size_t>(data.past.rows) != data.history.size() ||
        data.past.columns != data.future.columns)
        throw std::invalid_argument("conditioned forecast time feature dimensions differ");
    return data;
}
} // namespace trtmc::app

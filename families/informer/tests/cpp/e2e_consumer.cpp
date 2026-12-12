/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace {
struct Input {
    std::vector<float> past, mask, past_features, future_features, real;
    std::vector<std::int32_t> categories;
    trtmc::ConditionalForecastRequest view() {
        return {{past.data(), past.size()},
                {mask.data(), mask.size()},
                {{past_features.data(), past_features.size()}, 61, 2},
                {{future_features.data(), future_features.size()}, 24, 2},
                {categories.data(), categories.size()},
                {real.data(), real.size()}};
    }
};
Input parse(const nlohmann::json& json) {
    Input result;
    result.past = json.at("past_values").get<std::vector<float>>();
    result.mask = json.value("observed_mask", std::vector<float>{});
    result.categories = json.at("static_categorical_features").get<std::vector<std::int32_t>>();
    for (const auto& row : json.at("past_time_features"))
        for (const auto& value : row)
            result.past_features.push_back(value);
    for (const auto& row : json.at("future_time_features"))
        for (const auto& value : row)
            result.future_features.push_back(value);
    return result;
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: informer_e2e BUNDLE ROOT REQUESTS");
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IConditionalTimeSeriesForecast*>(model.get());
        if (!task)
            throw std::runtime_error("informer missing conditioned forecast Task");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto results = nlohmann::json::array();
        std::vector<float> first;
        for (const auto& json : requests) {
            auto input = parse(json);
            const auto result = task->forecast(input.view());
            if (result.shape != std::vector<std::int64_t>{24} || result.values.size() != 24)
                throw std::runtime_error("informer invalid public forecast shape");
            results.push_back(result.values);
            if (first.empty())
                first = result.values;
        }
        for (int mode = 0; mode < 13; ++mode) {
            auto input = parse(requests[0]);
            auto request = input.view();
            if (mode == 0)
                request.past_values = {nullptr, 61};
            if (mode == 1)
                request.past_values = {input.past.data(), 60};
            if (mode == 2) {
                input.mask.assign(61, 1.F);
                input.mask[0] = .5F;
                request = input.view();
            }
            if (mode == 3) {
                input.mask.assign(61, 1.F);
                input.mask[0] = 0;
                input.past[0] = 1;
                request = input.view();
            }
            if (mode == 4)
                input.categories[0] = 366;
            if (mode == 5)
                input.past_features[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 6)
                request.past_time_features.rows = 60;
            if (mode == 7)
                request.future_time_features.columns = 1;
            if (mode == 8)
                request.future_time_features.values = {nullptr, 48};
            if (mode == 9)
                request.static_categorical_features = {nullptr, 1};
            if (mode == 10) {
                input.real = {1};
                request = input.view();
            }
            if (mode == 11)
                request.observed_mask = {input.past.data(), 1};
            if (mode == 12)
                input.past[0] = std::numeric_limits<float>::infinity();
            bool rejected = false;
            try {
                task->forecast(request);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("informer accepted malformed native request");
        }
        auto input = parse(requests[0]);
        if (task->forecast(input.view()).values != first)
            throw std::runtime_error("informer state leaked after invalid requests");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

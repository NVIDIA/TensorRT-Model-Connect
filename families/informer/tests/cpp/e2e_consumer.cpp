/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "forecast_c.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/trtmc.hpp>
namespace {
struct Input {
    std::vector<float> past, past_features, future_features, real;
    std::vector<std::uint8_t> mask;
    std::vector<std::int32_t> categories;
    trtmc::SeriesAndCovariatesToPointForecastRequest view() const {
        return {{{{past.data(), past.size()}, 61, 1}, {mask.data(), mask.size()}},
                {{past_features.data(), past_features.size()}, 61, 2},
                {{future_features.data(), future_features.size()}, 24, 2},
                {categories.data(), categories.size()},
                {real.data(), real.size()}};
    }
};
Input parse(const nlohmann::json& json) {
    Input result;
    result.past = json.at("past_values").get<std::vector<float>>();
    for (float value : json.value("observed_mask", std::vector<float>{})) {
        if (value != 0 && value != 1)
            throw std::invalid_argument("nonbinary mask fixture");
        result.mask.push_back(static_cast<std::uint8_t>(value));
    }
    result.real = json.value("static_real_features", std::vector<float>{});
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
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto results = nlohmann::json::array();
        std::vector<float> first;
        std::vector<Input> inputs;
        for (const auto& row : requests)
            inputs.push_back(parse(row));
        std::vector<std::vector<float>> expected;
        {
            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);
            auto task = model.task<trtmc::SeriesAndCovariatesToPointForecast>();
            auto evaluate = [&](const trtmc::SeriesAndCovariatesToPointForecastRequest& req) {
                const auto result = task.run(req);
                const auto v = result.view();
                if (v.values.rows != 24 || v.values.columns != 1 || v.values.count != 24 ||
                    !v.values.data || v.axes.horizon_steps.size != 24 || !v.axes.horizon_steps.data)
                    throw std::runtime_error("invalid Informer result matrix or horizon");
                for (int i = 0; i < 24; ++i)
                    if (v.axes.horizon_steps.data[i] != i + 1)
                        throw std::runtime_error("incorrect horizon offset");
                return std::vector<float>(v.values.data, v.values.data + v.values.count);
            };
            for (const auto& input : inputs) {
                expected.push_back(evaluate(input.view()));
                results.push_back(expected.back());
            }
            first = expected.front();
            for (int mode = 0; mode < 13; ++mode) {
                const std::uint8_t one = 1;
                auto input = parse(requests[0]);
                auto request = input.view();
                if (mode == 0)
                    request.history.past_values.values = {nullptr, 61};
                if (mode == 1)
                    request.history.past_values.values = {input.past.data(), 60};
                if (mode == 2) {
                    input.mask.assign(61, 1.F);
                    input.mask[0] = 2;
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
                    request.history.observed = {&one, 1};
                if (mode == 12)
                    input.past[0] = std::numeric_limits<float>::infinity();
                bool rejected = false;
                try {
                    (void)task.run(request);
                } catch (const trtmc::Error& error) {
                    rejected = error.code() == TRTMC_INVALID_ARGUMENT ||
                               error.code() == TRTMC_INVALID_CONFIG;
                }
                if (!rejected)
                    throw std::runtime_error("informer accepted malformed native request");
            }
            auto input = parse(requests[0]);
            if (evaluate(input.view()) != first)
                throw std::runtime_error("informer state leaked after invalid requests");
        }
        std::vector<InformerForecastCase> c_cases;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            trtmc_series_covariates_request_v1 req{};
            req.history = {{input.past.data(), input.past.size(), 61, 1},
                           input.mask.data(),
                           input.mask.size()};
            req.past_time_features = {input.past_features.data(), input.past_features.size(), 61,
                                      2};
            req.future_time_features = {input.future_features.data(), input.future_features.size(),
                                        24, 2};
            req.static_categorical_features = {input.categories.data(), input.categories.size()};
            req.static_real_features = {input.real.data(), input.real.size()};
            c_cases.push_back({req, expected[i].data()});
        }
        if (!check_informer_c(argv[1], argv[2], c_cases.data(), c_cases.size()))
            throw std::runtime_error("Informer C11 result disagrees with C++17");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

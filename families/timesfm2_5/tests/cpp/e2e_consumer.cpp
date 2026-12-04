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

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: timesfm2_5_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITimeSeriesForecast*>(model.get());
        if (!task || std::string(task->task()) != "time_series_forecast")
            throw std::runtime_error("TimesFM 2.5 must expose the abstract forecast Task");
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            auto values = request.at("values").get<std::vector<float>>();
            std::vector<float> observed;
            if (request.value("explicit_observed", false))
                observed.assign(values.size(), 1.0F);
            const auto result = task->forecast(
                {{values.data(), values.size()}, {observed.data(), observed.size()}, 0});
            results.push_back({{"values", result.values}, {"shape", result.shape}});
        }
        for (int mode = 0; mode < 4; ++mode) {
            auto values = requests.at(0).at("values").get<std::vector<float>>();
            std::vector<float> observed;
            int frequency = 0;
            if (mode == 0)
                values.clear();
            if (mode == 1)
                values[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 2)
                frequency = 1;
            if (mode == 3)
                observed.assign(values.size(), 0.0F);
            bool rejected = false;
            try {
                task->forecast({{values.data(), values.size()},
                                {observed.data(), observed.size()},
                                frequency});
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("TimesFM 2.5 accepted an invalid request");
        }
        auto values = requests.at(0).at("values").get<std::vector<float>>();
        const auto recovered = task->forecast({{values.data(), values.size()}, {}, 0});
        if (recovered.values != results.at(0).at("values").get<std::vector<float>>())
            throw std::runtime_error("TimesFM 2.5 request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <exception>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/features.hpp>
#include <trtmc/trtmc.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " BUNDLE RUNTIME_ROOT\n";
        return 1;
    }
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextToTokenFeatures>();
        const auto requests = nlohmann::json::parse(std::cin);
        auto outputs = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto result = task.run({request.get<std::vector<std::int32_t>>()});
            const auto features = result.features();
            outputs.push_back({
                {"shape", {features.rows, features.columns}},
                {"values", std::vector<float>(features.values.begin(), features.values.end())},
            });
        }
        std::cout << outputs.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Ultrabert SDK consumer: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

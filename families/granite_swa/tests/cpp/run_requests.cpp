/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/features.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("Expected BUNDLE RUNTIME_DIR REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextToTokenFeatures>();
        auto output = nlohmann::json::array();
        for (const auto& ids : requests) {
            const auto result = task.run({ids.get<std::vector<std::int32_t>>()});
            const auto matrix = result.features();
            auto tokens = nlohmann::json::array();
            for (const auto& token : result.tokens()) {
                tokens.push_back({
                    {"token_id", token.token_id},
                    {"token_index", token.token_index},
                    {"input_index", token.input_index},
                    {"has_byte_offsets", token.has_byte_offsets != 0},
                });
            }
            output.push_back({
                {"shape", {matrix.rows, matrix.columns}},
                {"values", std::vector<float>(matrix.values.begin(), matrix.values.end())},
                {"tokens", std::move(tokens)},
            });
        }
        std::cout << output.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

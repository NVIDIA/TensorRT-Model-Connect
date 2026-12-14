/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/features.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: test_kolors_sdk_cpp BUNDLE RUNTIME_ROOT TOKEN_IDS_JSON\n";
        return 2;
    }
    try {
        std::ifstream input(argv[3]);
        if (!input)
            throw std::runtime_error("could not open Kolors token inputs");
        const auto requests =
            nlohmann::json::parse(input).get<std::vector<std::vector<std::int32_t>>>();
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextToTokenFeatures>();

        auto outputs = nlohmann::json::array();
        for (const auto& ids : requests) {
            const auto result = task.run({trtmc::TextSource{ids}});
            const auto features = result.features();
            auto tokens = nlohmann::json::array();
            for (const auto& token : result.tokens()) {
                nlohmann::json offsets = nullptr;
                if (token.has_byte_offsets)
                    offsets = nlohmann::json::array({token.byte_begin, token.byte_end});
                tokens.push_back({{"token_id", token.token_id},
                                  {"token_index", token.token_index},
                                  {"input_index", token.input_index},
                                  {"byte_offsets", offsets}});
            }
            outputs.push_back(
                {{"shape", {features.rows, features.columns}},
                 {"values", std::vector<float>(features.values.begin(), features.values.end())},
                 {"tokens", std::move(tokens)}});
        }
        std::cout << outputs.dump() << '\n';
        if (!std::cout)
            throw std::runtime_error("could not write Kolors token features");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <trtmc/features.hpp>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: sdk_consumer <bundle> <runtime-root> <input-text-file>\n";
        return 1;
    }
    try {
        const std::ifstream::openmode mode = std::ios::binary;
        std::ifstream input(argv[3], mode);
        if (!input)
            throw std::runtime_error("Unable to open the request file");
        const std::string text{std::istreambuf_iterator<char>(input),
                               std::istreambuf_iterator<char>()};
        if (input.bad())
            throw std::runtime_error("Unable to read the request file");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToTokenFeatures>();
        auto result = task.run(trtmc::TextToTokenFeaturesRequest{text});
        auto features = result.features();
        auto tokens = nlohmann::json::array();
        for (const auto& token : result.tokens())
            tokens.push_back({token.token_id, token.token_index, token.input_index});
        const nlohmann::json record{
            {"token_map", std::move(tokens)},
            {"shape", {features.rows, features.columns}},
            {"values", std::vector<float>(features.values.begin(), features.values.end())},
        };
        std::cout << record.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

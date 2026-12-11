/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/text.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        std::string prompt = input.at("prompt");
        std::vector<int32_t> ids;
        trtmc::ConditionalTextGenerationRequest request{prompt};
        if (input.contains("source_ids")) {
            ids = input.at("source_ids").get<std::vector<int32_t>>();
            request.source = ids;
        }
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto result = model.task<trtmc::ConditionalTextGeneration>().run(
            request, {{"max_new_tokens", input.at("max_new_tokens").get<int64_t>()}});
        auto tokens = result.token_ids();
        std::ofstream(argv[4]) << nlohmann::json{{"text", std::string(result.text())},
                                                 {"token_ids", std::vector<int32_t>(tokens.begin(),
                                                                                    tokens.end())}}
                                      .dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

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
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto result = model.task<trtmc::ContextQuestionAnswering>().run(
            {input.at("question").get<std::string>(), input.at("context").get<std::string>()},
            {{"max_new_tokens", input.at("max_new_tokens").get<int64_t>()}});
        const auto ids = result.token_ids();
        std::vector<int32_t> tokens(ids.begin(), ids.end());
        std::ofstream(argv[4]) << nlohmann::json{
            {"text", std::string(result.text())},
            {"token_ids", tokens}}.dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

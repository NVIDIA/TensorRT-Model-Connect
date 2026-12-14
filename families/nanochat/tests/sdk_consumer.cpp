/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        std::ifstream input(argv[3], std::ios::binary);
        if (!input)
            throw std::runtime_error("Cannot open the input prompt file");
        const std::string text{std::istreambuf_iterator<char>(input), {}};
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextContinuation>();
        trtmc::TextContinuationRequest request;
        request.prefix = text;
        trtmc::Config config;
        config.add("max_new_tokens", static_cast<std::int64_t>(std::stoll(argv[4])));
        config.add("temperature", 0.0);
        const auto result = task.run(request, config);
        auto ids = nlohmann::json::array();
        for (const auto id : result.token_ids())
            ids.push_back(id);
        std::cout << nlohmann::json{{"text", result.text()}, {"token_ids", ids}}.dump() << '\n';
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

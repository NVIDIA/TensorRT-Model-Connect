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
#include <trtmc/trtmc.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT PROMPT_FILE MAX_NEW_TOKENS\n";
        return 2;
    }
    try {
        std::ifstream file(argv[3], std::ios::binary);
        if (!file)
            throw std::invalid_argument("Could not open the prompt file");
        const std::string prompt{std::istreambuf_iterator<char>(file), {}};
        std::size_t used = 0;
        const auto count = std::stoll(argv[4], &used);
        if (used != std::string_view(argv[4]).size())
            throw std::invalid_argument("Expected an integer token count");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextContinuation>();
        trtmc::TextContinuationRequest request{prompt};
        trtmc::Config config;
        config.add("max_new_tokens", static_cast<std::int64_t>(count));
        const auto result = task.run(request, config);
        const auto ids = result.token_ids();
        const nlohmann::json output{
            {"text", result.text()},
            {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())}};
        std::cout << output.dump() << '\n';
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/text.hpp>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT\n";
        return 2;
    }
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::ConditionalTextGeneration>();
        if (task.config_fields().size() != 2)
            throw std::runtime_error("prophetnet must expose exactly 2 config fields");
        const auto requests = nlohmann::json::parse(std::cin);
        auto results = nlohmann::json::array();
        for (const auto& request : requests) {
            trtmc::Config config;
            if (request.contains("max_new_tokens"))
                config.add("max_new_tokens", request.at("max_new_tokens").get<std::int64_t>());
            if (request.contains("num_beams"))
                config.add("num_beams", request.at("num_beams").get<std::int64_t>());
            trtmc::TextSource source;
            if (request.contains("tokens"))
                source = request.at("tokens").get<std::vector<std::int32_t>>();
            else
                source = request.at("text").get<std::string>();
            const auto result = task.run({std::move(source)}, config);
            const auto tokens = result.token_ids();
            results.push_back({
                {"task", "conditional_text_generation"},
                {"text", result.text()},
                {"token_ids", std::vector<std::int32_t>(tokens.begin(), tokens.end())},
            });
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

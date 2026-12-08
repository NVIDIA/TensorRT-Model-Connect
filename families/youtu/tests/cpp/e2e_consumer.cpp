/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/youtu/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: youtu_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITextGeneration*>(model.get());
        if (!task || std::string(task->task()) != "text_generation")
            throw std::runtime_error("Youtu must expose the abstract text generation Task");
        const trtmc::BundleReader bundle(argv[1]);
        const auto data = bundle.read_section("tokenizer.json");
        const auto runtime = bundle.read_section("runtime.json");
        const auto vocab_size = nlohmann::json::parse(runtime.begin(), runtime.end())
                                    .at("vocab_size")
                                    .get<std::size_t>();
        auto tokenizer =
            trtmc::youtu::CreateBpeTokenizer(data.data(), data.size(), vocab_size, true);
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = request.at("max_new_tokens");
            const auto prompt = request.at("prompt").get<std::string>();
            const auto result = task->generate(prompt, config);
            results.push_back({{"token_ids", result.token_ids},
                               {"text", result.text},
                               {"source_ids", tokenizer->encode(prompt)}});
        }
        // An invalid request must leave this same loaded Task usable.
        for (const auto limit : {0, -1, 1000000}) {
            trtmc::TextGenerationConfig invalid;
            invalid.max_new_tokens = limit;
            bool rejected = false;
            try {
                task->generate("invalid token budget", invalid);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("Youtu accepted an invalid token budget");
        }
        const auto& first = requests.at(0);
        trtmc::TextGenerationConfig config;
        config.max_new_tokens = first.at("max_new_tokens");
        const auto prompt = first.at("prompt").get<std::string>();
        const auto recovered = task->generate(prompt, config);
        constexpr std::int32_t expected_default = 16;
        if (config.max_new_tokens != expected_default ||
            task->default_max_new_tokens() != expected_default ||
            task->generate_with_default_limit(prompt).token_ids != recovered.token_ids ||
            task->generate(prompt).token_ids != recovered.token_ids)
            throw std::runtime_error("Youtu did not apply its default generation limit");
        bool rejected_explicit_default = false;
        try {
            task->generate(prompt, trtmc::TextGenerationConfig{});
        } catch (const std::invalid_argument&) {
            rejected_explicit_default = true;
        }
        if (!rejected_explicit_default)
            throw std::runtime_error("Youtu accepted an explicit limit beyond remaining capacity");
        if (recovered.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("Youtu request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

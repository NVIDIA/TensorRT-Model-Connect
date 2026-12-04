/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/falcon_mamba/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: falcon_mamba_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITextGeneration*>(model.get());
        if (!task || std::string(task->task()) != "text_generation")
            throw std::runtime_error("Falcon-Mamba must expose the abstract text generation Task");
        const trtmc::BundleReader bundle(argv[1]);
        const auto data = bundle.read_section("tokenizer.json");
        auto tokenizer = trtmc::falcon_mamba::CreateBpeTokenizer(data.data(), data.size(), true);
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
        const auto metadata = bundle.read_section("runtime.json");
        const auto capacity = nlohmann::json::parse(metadata.begin(), metadata.end())
                                  .at("max_sequence_length")
                                  .get<std::int32_t>();
        std::string long_prompt;
        for (int i = 0; i < capacity / 2; ++i)
            long_prompt += " test";
        const auto prefix = static_cast<std::int32_t>(tokenizer->encode(long_prompt).size());
        if (prefix < 2 || prefix >= capacity)
            throw std::runtime_error("Falcon-Mamba capacity probe has an invalid prefix");
        trtmc::TextGenerationConfig overflow;
        overflow.max_new_tokens = capacity - prefix + 1;
        bool rejected = false;
        try {
            task->generate(long_prompt, overflow);
        } catch (const std::invalid_argument& error) {
            rejected = std::string_view(error.what()) ==
                       "falcon_mamba request exceeds bundle sequence capacity";
        }
        if (!rejected)
            throw std::runtime_error("Falcon-Mamba accepted cache overflow");
        const auto& first = requests.at(0);
        trtmc::TextGenerationConfig config;
        config.max_new_tokens = first.at("max_new_tokens");
        const auto recovered = task->generate(first.at("prompt"), config);
        if (recovered.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("Falcon-Mamba request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

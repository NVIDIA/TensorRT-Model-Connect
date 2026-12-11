/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/biogpt/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/config.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: biogpt_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITextGeneration*>(model.get());
        const trtmc::BundleReader bundle(argv[1]);
        if (!task || bundle.info().task != task->task() ||
            (bundle.info().task != "text_continuation" && bundle.info().task != "text_generation"))
            throw std::runtime_error("BioGPT must retain its direct text-generation interface");
        const auto data = bundle.read_section("tokenizer.json");
        auto tokenizer = trtmc::biogpt::CreateBpeTokenizer(data.data(), data.size(), true);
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
        const auto& prompt = requests.at(0).at("prompt").get_ref<const std::string&>();
        const auto default_result = task->generate(prompt);
        if (default_result.token_ids.empty() || default_result.token_ids.size() > 128)
            throw std::runtime_error("BioGPT default generation produced invalid output");

        // An invalid request must leave this same loaded Task usable.
        trtmc::TextGenerationConfig overflow;
        overflow.max_new_tokens = 1000000;
        bool rejected = false;
        try {
            task->generate("overflow", overflow);
        } catch (const trtmc::internal::ConfigError&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("BioGPT accepted cache overflow");
        const auto& first = requests.at(0);
        trtmc::TextGenerationConfig config;
        config.max_new_tokens = first.at("max_new_tokens");
        rejected = false;
        try {
            task->generate(std::string(64 * 1024 + 1, ' '), config);
        } catch (const trtmc::internal::ConfigError& error) {
            rejected = std::string_view(error.what()).find("64 KiB preprocessing limit") !=
                       std::string_view::npos;
        }
        if (!rejected)
            throw std::runtime_error("BioGPT accepted a prompt beyond the byte limit");
        const auto recovered = task->generate(first.at("prompt"), config);
        if (recovered.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("BioGPT request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

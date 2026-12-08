/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/config.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: seamless_m4t_e2e BUNDLE ROOT REQUESTS");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITextGeneration*>(model.get());
        if (!task || task->default_max_new_tokens() != 128)
            throw std::runtime_error("seamless_m4t missing translation Task");
        auto results = nlohmann::json::array();
        for (const auto& request : requests) {
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = request.at("max_new_tokens");
            config.source_language_token_id = request.at("source_language_token_id");
            config.forced_bos_token_id = request.at("target_language_token_id");
            const auto result = task->generate(request.at("prompt"), config);
            results.push_back({{"text", result.text}, {"token_ids", result.token_ids}});
        }
        for (int mode = 0; mode < 12; ++mode) {
            auto prompt = requests[0].at("prompt").get<std::string>();
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = 16;
            if (mode == 0)
                prompt = "";
            if (mode == 1)
                prompt = std::string(10000, '?');
            if (mode == 2)
                prompt = std::string(1, static_cast<char>(0xff));
            if (mode == 3)
                config.max_new_tokens = 0;
            if (mode == 4)
                config.max_new_tokens = 129;
            if (mode == 5)
                config.top_k = 2;
            if (mode == 6)
                config.source_language_token_id = 0;
            if (mode == 7)
                config.forced_bos_token_id = 0;
            if (mode == 8)
                config.text_generation_mode = "chat";
            if (mode == 9)
                config.eos_token_id = 2;
            if (mode == 10)
                config.system_prompt = "unsupported";
            if (mode == 11)
                config.use_chat_template = true;
            bool rejected = false;
            try {
                task->generate(prompt, config);
            } catch (const trtmc::internal::ConfigError&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("seamless_m4t accepted an unsupported request");
        }
        trtmc::TextGenerationConfig config;
        config.max_new_tokens = requests[0].at("max_new_tokens");
        config.source_language_token_id = requests[0].at("source_language_token_id");
        config.forced_bos_token_id = requests[0].at("target_language_token_id");
        const auto recovered = task->generate(requests[0].at("prompt"), config);
        if (recovered.text != results[0].at("text") ||
            recovered.token_ids != results[0].at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("seamless_m4t state leaked after rejected requests");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

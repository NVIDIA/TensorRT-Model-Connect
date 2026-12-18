/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: mimo_v2_flash_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITextGeneration*>(loaded.get());
        if (!task || std::string(task->task()) != "text_generation" ||
            task->default_max_new_tokens() != 8)
            throw std::runtime_error("mimo_v2_flash must expose the text generation Task");
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            trtmc::TextGenerationConfig c;
            c.max_new_tokens = request.at("max_new_tokens");
            c.use_chat_template = request.at("use_chat_template");
            c.system_prompt = request.at("system_prompt");
            c.enable_thinking = request.at("enable_thinking");
            const auto result = task->generate(request.at("prompt"), c);
            const nlohmann::json actual{{"token_ids", result.token_ids}, {"text", result.text}};
            if (request.contains("expected_token_ids")) {
                const nlohmann::json expected{{"token_ids", request.at("expected_token_ids")},
                                              {"text", request.at("expected_text")}};
                if (actual != expected)
                    throw std::runtime_error("mimo_v2_flash generation differs on request " +
                                             std::to_string(results.size()) + ", expected " +
                                             expected.dump() + ", got " + actual.dump());
            }
            results.push_back(actual);
            if (request.value("reject_without_thinking", false)) {
                c.enable_thinking = false;
                bool rejected = false;
                try {
                    task->generate(request.at("prompt"), c);
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                if (!rejected)
                    throw std::runtime_error(
                        "mimo_v2_flash thinking switch did not change prompt capacity");
            }
        }
        int invalid = 0;
        for (int variant = 0; variant < 14; ++variant) {
            trtmc::TextGenerationConfig c;
            c.max_new_tokens = 1;
            std::string prompt = "Hello";
            if (variant == 0)
                c.max_new_tokens = 0;
            if (variant == 1)
                c.max_new_tokens = 9;
            if (variant == 2)
                c.top_k = 2;
            if (variant == 3)
                c.temperature = .5F;
            if (variant == 4)
                c.eos_token_id = 99;
            if (variant == 5)
                c.system_prompt = "unrendered";
            if (variant == 6)
                prompt = "";
            if (variant == 7)
                prompt = std::string(1, static_cast<char>(0xff));
            if (variant == 8)
                prompt = std::string(20000, 'a');
            if (variant == 9)
                c.initial_latents = {0};
            if (variant == 10)
                c.text_generation_mode = "speed";
            if (variant == 11)
                c.repetition_penalty = 1.2F;
            if (variant == 12)
                c.enable_thinking = false;
            if (variant == 13)
                prompt = std::string(195, '1');
            try {
                task->generate(prompt, c);
            } catch (const std::invalid_argument&) {
                ++invalid;
            }
        }
        if (invalid != 14)
            throw std::runtime_error("mimo_v2_flash accepted an unsupported request");
        const auto& first = requests.at(0);
        trtmc::TextGenerationConfig c;
        c.max_new_tokens = first.at("max_new_tokens");
        c.use_chat_template = first.at("use_chat_template");
        c.system_prompt = first.at("system_prompt");
        c.enable_thinking = first.at("enable_thinking");
        const auto recovered = task->generate(first.at("prompt"), c);
        if (recovered.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>() ||
            recovered.text != results.at(0).at("text").get<std::string>())
            throw std::runtime_error("mimo_v2_flash request state leaked");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

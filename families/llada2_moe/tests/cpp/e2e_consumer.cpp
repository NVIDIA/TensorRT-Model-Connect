/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
trtmc::TextGenerationConfig config_for(const nlohmann::json& r) {
    trtmc::TextGenerationConfig c;
    c.max_new_tokens = r.at("max_new_tokens");
    c.temperature = 0;
    c.use_chat_template = r.at("use_chat_template");
    c.system_prompt = r.at("system_prompt");
    c.text_generation_mode = r.at("mode");
    c.block_length = 8;
    c.confidence_threshold = r.at("threshold");
    return c;
}
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: llada2_moe_e2e BUNDLE ROOT INPUTS");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITextGeneration*>(model.get());
        if (!task)
            throw std::runtime_error("llada2_moe missing text-generation Task");
        auto results = nlohmann::json::array();
        std::vector<std::int32_t> first;
        for (const auto& r : requests) {
            const auto result = task->generate(r.at("prompt"), config_for(r));
            results.push_back({{"text", result.text}, {"tokens", result.token_ids}});
            if (first.empty())
                first = result.token_ids;
        }
        for (int mode = 0; mode < 17; ++mode) {
            auto c = config_for(requests[0]);
            auto prompt = requests[0].at("prompt").get<std::string>();
            if (mode == 0)
                c.max_new_tokens = 0;
            if (mode == 1)
                c.max_new_tokens = 129;
            if (mode == 2)
                c.block_length = 16;
            if (mode == 3)
                c.temperature = .5;
            if (mode == 4)
                c.top_k = 2;
            if (mode == 5)
                c.top_p = .9;
            if (mode == 6)
                c.min_p = .1;
            if (mode == 7)
                c.repetition_penalty = 1.1;
            if (mode == 8)
                c.seed = -2;
            if (mode == 9)
                c.text_generation_mode = "invalid";
            if (mode == 10)
                c.confidence_threshold = std::numeric_limits<float>::quiet_NaN();
            if (mode == 11)
                c.confidence_threshold = 1.1;
            if (mode == 12)
                prompt = "";
            if (mode == 13)
                prompt = std::string(1, static_cast<char>(0xff));
            if (mode == 14)
                prompt = std::string(10000, '?');
            if (mode == 15)
                c.guidance_scale = 1;
            if (mode == 16)
                c.lora_adapter_id = "unsupported";
            bool rejected = false;
            try {
                task->generate(prompt, c);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("llada2_moe accepted an unsupported request");
        }
        if (task->generate(requests[0].at("prompt"), config_for(requests[0])).token_ids != first)
            throw std::runtime_error("llada2_moe request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

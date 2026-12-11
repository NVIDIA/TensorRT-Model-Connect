/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: glm4v_moe_e2e BUNDLE RUNTIME_ROOT INPUTS_JSON");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IVisionLanguageGeneration*>(model.get());
        if (!task)
            throw std::runtime_error("glm4v_moe missing vision-language Task");
        auto results = nlohmann::json::array();
        std::vector<float> first;
        int first_h = 0, first_w = 0;
        for (const auto& item : requests) {
            const int h = item.at("height"), w = item.at("width");
            if (h <= 0 || w <= 0 || h > 8192 || w > 8192)
                throw std::invalid_argument("invalid RGB fixture geometry");
            std::vector<float> pixels(static_cast<std::size_t>(h) * w * 3);
            std::ifstream input(item.at("file").get<std::string>(), std::ios::binary);
            input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!input)
                throw std::runtime_error("cannot read RGB fixture");
            if (results.empty()) {
                first = pixels;
                first_h = h;
                first_w = w;
            }
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = item.at("max_new_tokens");
            config.use_chat_template = item.value("use_chat_template", false);
            config.enable_thinking = item.value("enable_thinking", true);
            config.system_prompt = item.value("system_prompt", std::string{});
            const auto output = task->generate(item.at("prompt"), pixels.data(), h, w, config);
            results.push_back({{"text", output.text}, {"token_ids", output.token_ids}});
        }
        for (int mode = 0; mode < 17; ++mode) {
            auto pixels = first;
            auto prompt = requests.at(0).at("prompt").get<std::string>();
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = requests.at(0).at("max_new_tokens");
            config.use_chat_template = requests.at(0).value("use_chat_template", false);
            config.enable_thinking = requests.at(0).value("enable_thinking", true);
            config.system_prompt = requests.at(0).value("system_prompt", std::string{});
            if (mode == 2)
                pixels[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 3)
                pixels[0] = 1.1F;
            if (mode == 4) {
                prompt.clear();
                for (int i = 0; i < 400; ++i)
                    prompt += "Hello ";
            }
            if (mode == 5)
                config.max_new_tokens = 0;
            if (mode == 6)
                config.top_k = 2;
            if (mode == 7)
                config.eos_token_id = 99;
            if (mode == 8) {
                config.use_chat_template = false;
                config.system_prompt = "requires chat";
            }
            if (mode == 9)
                config.max_new_tokens = 9;
            if (mode == 10)
                config.temperature = .5F;
            if (mode == 11)
                prompt = std::string(1, static_cast<char>(0xff));
            if (mode == 12)
                config.initial_latents = {0};
            if (mode == 13)
                config.lora_adapter_id = "unsupported";
            if (mode == 14) {
                config.use_chat_template = false;
                config.enable_thinking = false;
            }
            if (mode == 15)
                config.source_language_token_id = 7;
            if (mode == 16)
                prompt = "<|image|>";
            bool rejected = false;
            try {
                task->generate(prompt, mode == 0 ? nullptr : pixels.data(), mode == 1 ? 0 : first_h,
                               first_w, config);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error(
                    "glm4v_moe accepted an invalid image or generation request");
        }
        trtmc::TextGenerationConfig config;
        config.max_new_tokens = requests.at(0).at("max_new_tokens");
        config.use_chat_template = requests.at(0).value("use_chat_template", false);
        config.enable_thinking = requests.at(0).value("enable_thinking", true);
        config.system_prompt = requests.at(0).value("system_prompt", std::string{});
        const auto recovered =
            task->generate(requests.at(0).at("prompt"), first.data(), first_h, first_w, config);
        if (recovered.text != results.at(0).at("text") ||
            recovered.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("glm4v_moe state leaked after rejected request");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/config.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: glm4v_e2e BUNDLE RUNTIME_ROOT INPUTS_JSON");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IVisionLanguageGeneration*>(model.get());
        if (!task)
            throw std::runtime_error("glm4v missing vision-language Task");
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
            const auto output = task->generate(item.at("prompt"), pixels.data(), h, w, config);
            results.push_back({{"text", output.text}, {"token_ids", output.token_ids}});
        }
        for (int mode = 0; mode < 9; ++mode) {
            auto pixels = first;
            auto prompt = requests.at(0).at("prompt").get<std::string>();
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = requests.at(0).at("max_new_tokens");
            config.use_chat_template = requests.at(0).value("use_chat_template", false);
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
            bool rejected = false;
            try {
                task->generate(prompt, mode == 0 ? nullptr : pixels.data(), mode == 1 ? 0 : first_h,
                               first_w, config);
            } catch (const trtmc::internal::ConfigError&) {
                rejected = true;
            } catch (const std::exception&) {
                rejected = mode > 1;
            }
            if (!rejected)
                throw std::runtime_error("glm4v accepted an invalid image or generation request");
        }
        trtmc::TextGenerationConfig config;
        config.max_new_tokens = requests.at(0).at("max_new_tokens");
        config.use_chat_template = requests.at(0).value("use_chat_template", false);
        const auto recovered =
            task->generate(requests.at(0).at("prompt"), first.data(), first_h, first_w, config);
        if (recovered.text != results.at(0).at("text") ||
            recovered.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("glm4v state leaked after rejected request");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

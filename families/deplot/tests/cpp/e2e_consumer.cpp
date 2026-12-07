/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: deplot_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        auto owner = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IVisionLanguageGeneration*>(owner.get());
        if (!task || std::string(task->task()) != "vision_language_generation")
            throw std::runtime_error(
                "deplot must expose the abstract vision-language generation Task");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto height = request.at("height").get<std::int32_t>(),
                       width = request.at("width").get<std::int32_t>();
            const auto prompt = request.at("prompt").get<std::string>();
            std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3);
            std::ifstream image(request.at("pixels").get<std::string>(), std::ios::binary);
            image.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!image)
                throw std::runtime_error("deplot test image is truncated");
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = request.at("max_new_tokens");
            const auto result = task->generate(prompt, pixels.data(), height, width, config);
            results.push_back({{"token_ids", result.token_ids}, {"text", result.text}});
            bool rejected = false;
            try {
                task->generate("unsupported question", pixels.data(), height, width, config);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error(
                    "deplot accepted a different question than its rendered instruction");
            config.max_new_tokens = 1000000;
            rejected = false;
            try {
                task->generate(prompt, pixels.data(), height, width, config);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("deplot accepted decoder overflow");
            config.max_new_tokens = request.at("max_new_tokens");
            pixels[0] = std::numeric_limits<float>::quiet_NaN();
            rejected = false;
            try {
                task->generate(prompt, pixels.data(), height, width, config);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("deplot accepted nonfinite input");
        }
        if (results.at(0) != results.back())
            throw std::runtime_error("deplot retained image or cache state after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

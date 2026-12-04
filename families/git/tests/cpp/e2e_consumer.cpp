/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/git/runtime/image_preprocess.h"
#include "families/git/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: git_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON OUTPUT_DIRECTORY");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        const trtmc::BundleReader bundle(argv[1]);
        const auto metadata = bundle.read_section("runtime.json"),
                   bytes = bundle.read_section("tokenizer.json");
        const auto json = nlohmann::json::parse(metadata.begin(), metadata.end());
        trtmc::GitPreprocessConfig preprocess;
        preprocess.input_image_h = preprocess.input_image_w = json.at("image_size");
        preprocess.shortest_edge = json.at("shortest_edge");
        preprocess.image_mean = json.at("image_mean").get<std::vector<float>>();
        preprocess.image_std = json.at("image_std").get<std::vector<float>>();
        preprocess.resample = trtmc::GitResample::kBicubic;
        auto tokenizer = trtmc::git::CreateWordPieceTokenizer(bytes.data(), bytes.size(), true);
        auto model = trtmc::load_task(bundle, argv[2]);
        auto* task = dynamic_cast<trtmc::IVisionLanguageGeneration*>(model.get());
        if (!task || std::string(task->task()) != "vision_language_generation")
            throw std::runtime_error(
                "GIT must expose the abstract vision-language generation Task");
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            auto pixels = request.at("pixels").get<std::vector<float>>();
            const auto height = request.at("height").get<std::int32_t>(),
                       width = request.at("width").get<std::int32_t>();
            if (height <= 0 || width <= 0 ||
                pixels.size() != static_cast<std::size_t>(height) * width * 3)
                throw std::invalid_argument("GIT fixture storage disagrees with its dimensions");
            const auto normalized =
                trtmc::preprocess_git_image(pixels.data(), height, width, preprocess);
            std::ofstream boundary(std::string(argv[4]) + "/pixels-" +
                                       std::to_string(results.size()) + ".f32",
                                   std::ios::binary);
            boundary.write(reinterpret_cast<const char*>(normalized.data()),
                           normalized.size() * sizeof(float));
            if (!boundary)
                throw std::runtime_error("cannot save GIT preprocessing boundary");
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = request.at("max_new_tokens");
            config.top_k = 1;
            config.use_chat_template = false;
            const auto prompt = request.at("prompt").get<std::string>();
            const auto result = task->generate(prompt, pixels.data(), height, width, config);
            auto source_ids = tokenizer->encode(prompt);
            source_ids.pop_back();
            results.push_back({{"source_ids", source_ids},
                               {"token_ids", result.token_ids},
                               {"text", result.text}});
        }
        const auto& first = requests.at(0);
        auto pixels = first.at("pixels").get<std::vector<float>>();
        trtmc::TextGenerationConfig config;
        config.top_k = 1;
        config.use_chat_template = false;
        config.max_new_tokens = first.at("max_new_tokens");
        for (int mode = 0; mode < 4; ++mode) {
            auto corrupted = pixels;
            auto invalid = config;
            if (mode == 0)
                corrupted[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 1)
                invalid.max_new_tokens = 1000000;
            if (mode == 2)
                invalid.use_chat_template = true;
            bool rejected = false;
            try {
                task->generate(first.at("prompt"), corrupted.data(),
                               mode == 3 ? 0 : first.at("height").get<int>(), first.at("width"),
                               invalid);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("GIT accepted an invalid captioning request");
        }
        const auto retry = task->generate(first.at("prompt"), pixels.data(), first.at("height"),
                                          first.at("width"), config);
        if (retry.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("GIT request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

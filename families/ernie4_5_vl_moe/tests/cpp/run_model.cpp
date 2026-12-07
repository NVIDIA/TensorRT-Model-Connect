/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/language.hpp"

#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        nlohmann::json request;
        std::cin >> request;
        const auto prompt = request.at("prompt").get<std::string>();
        std::deque<std::vector<uint8_t>> pixels;
        std::vector<trtmc::ImageInput> frames;
        for (const auto& frame : request.at("frames")) {
            std::ifstream file(frame.at("path").get<std::string>(), std::ios::binary);
            if (!file)
                throw std::runtime_error("Could not open decoded test frame");
            auto& rgb = pixels.emplace_back(std::istreambuf_iterator<char>(file),
                                            std::istreambuf_iterator<char>());
            frames.emplace_back(trtmc::Span<const uint8_t>{rgb.data(), rgb.size()},
                                frame.at("height").get<uint32_t>(),
                                frame.at("width").get<uint32_t>());
        }
        trtmc::LoadOptions load;
        load.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], load);
        trtmc::Config config;
        config.add("max_new_tokens", request.at("max_new_tokens").get<int64_t>());
        config.add("thinking_mode", request.at("thinking").get<bool>());
        const auto result = [&]() {
            if (request.at("video").get<bool>()) {
                const auto task = model.task<trtmc::VideoTextToText>();
                return task.run(
                    trtmc::VideoTextToTextRequest::from_parts(
                        {trtmc::VideoInput{std::move(frames)}, trtmc::TextPart{prompt}}),
                    config);
            }
            const auto task = model.task<trtmc::ImagesTextToText>();
            return task.run(
                trtmc::ImagesTextToTextRequest::from_parts({frames.at(0), trtmc::TextPart{prompt}}),
                config);
        }();
        const nlohmann::json output{
            {"text", result.text()},
            {"token_ids",
             std::vector<int32_t>(result.token_ids().begin(), result.token_ids().end())},
        };
        std::cout << output.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

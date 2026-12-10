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
    if (argc != 5) {
        std::cerr << "usage: llava_onevision_inference_test BUNDLE RUNTIME_ROOT REQUEST.json "
                     "RESULT.json\n";
        return 2;
    }
    try {
        std::ifstream input(argv[3]);
        nlohmann::json request;
        input >> request;
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        std::deque<std::vector<uint8_t>> buffers;
        std::vector<trtmc::ImageInput> images;
        for (const auto& image : request.at("files")) {
            std::ifstream file(image.at("path").get<std::string>(), std::ios::binary);
            if (!file)
                throw std::runtime_error("Cannot read the RGB fixture");
            buffers.emplace_back(std::istreambuf_iterator<char>(file),
                                 std::istreambuf_iterator<char>());
            const auto& pixels = buffers.back();
            images.emplace_back(trtmc::Span<const uint8_t>{pixels.data(), pixels.size()},
                                image.at("height").get<uint32_t>(),
                                image.at("width").get<uint32_t>());
        }
        trtmc::Config config;
        config.add("max_new_tokens", request.at("max_new_tokens").get<int64_t>());
        config.add("temperature", 0.0);
        if (request.contains("top_p"))
            config.add("top_p", request.at("top_p").get<double>());
        const trtmc::TextPart text{request.at("prompt").get<std::string>()};
        const auto result = [&] {
            if (request.at("video") == true)
                return model.task<trtmc::VideoTextToText>().run(
                    trtmc::VideoTextToTextRequest::from_parts(
                        {trtmc::VideoInput{std::move(images)}, text}),
                    config);
            std::vector<trtmc::ImagesTextPart> parts;
            for (auto image : images)
                parts.emplace_back(image);
            parts.emplace_back(text);
            return model.task<trtmc::ImagesTextToText>().run(
                trtmc::ImagesTextToTextRequest::from_parts(std::move(parts)), config);
        }();
        const auto ids = result.token_ids();
        const auto output = nlohmann::json{
            {"text", std::string(result.text())},
            {"token_ids", std::vector<int32_t>(ids.begin(), ids.end())},
            {"prefill_ms", result.prefill_ms()},
            {"decode_ms", result.decode_ms()},
        };
        std::ofstream file(argv[4]);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file << output.dump(2) << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/language.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        std::ifstream image_file(input.at("pixels").get<std::string>(), std::ios::binary);
        std::vector<uint8_t> pixels((std::istreambuf_iterator<char>(image_file)), {});
        if (pixels.size() != 512 * 512 * 3)
            throw std::invalid_argument("test input must contain 512x512 RGB pixels");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        trtmc::ImageInput image({pixels.data(), pixels.size()}, 512, 512);
        trtmc::TextPart question{input.at("prompt").get<std::string>()};
        std::vector<trtmc::ImagesTextPart> parts;
        if (input.at("image_first").get<bool>())
            parts = {image, question};
        else
            parts = {question, image};
        auto result = model.task<trtmc::ImagesTextToText>().run(
            trtmc::ImagesTextToTextRequest::from_parts(std::move(parts)),
            {{"max_new_tokens", input.at("max_new_tokens").get<int64_t>()}});
        const auto ids = result.token_ids();
        const std::vector<int32_t> tokens(ids.begin(), ids.end());
        std::ofstream(argv[4]) << nlohmann::json{
            {"text", std::string(result.text())},
            {"token_ids", tokens}}.dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

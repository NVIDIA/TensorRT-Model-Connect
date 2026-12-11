/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/language.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        auto pixels = input.at("pixels").get<std::vector<uint8_t>>();
        const auto height = input.at("height").get<uint32_t>(),
                   width = input.at("width").get<uint32_t>();
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::ImagesTextToText>();
        std::vector<trtmc::ImagesTextPart> parts{
            trtmc::ImageInput({pixels.data(), pixels.size()}, height, width),
            trtmc::TextPart{input.value("prompt", std::string{})}};
        auto result = task.run(trtmc::ImagesTextToTextRequest::from_parts(std::move(parts)));
        const auto ids = result.token_ids();
        std::ofstream output;
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.open(argv[4]);
        output << nlohmann::json{
            {"text", result.text()},
            {"token_ids", std::vector<int32_t>(ids.begin(), ids.end())},
        }.dump();
        output.close();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

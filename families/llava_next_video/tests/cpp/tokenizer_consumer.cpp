/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next_video/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: llava_next_video_tokenizer MODEL INPUTS");
        std::ifstream model(argv[1], std::ios::binary), input(argv[2]);
        const std::string data((std::istreambuf_iterator<char>(model)), {});
        trtmc::llava_next_video::Tokenizer tokenizer(data);
        const auto requests = nlohmann::json::parse(input);
        nlohmann::json result = {{"ids", nlohmann::json::array()},
                                 {"decoded", nlohmann::json::array()}};
        for (const auto& prompt : requests.at("prompts"))
            result["ids"].push_back(tokenizer.encode_prompt(prompt));
        for (const auto& ids : requests.at("decode"))
            result["decoded"].push_back(tokenizer.decode(ids.get<std::vector<std::int32_t>>()));
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

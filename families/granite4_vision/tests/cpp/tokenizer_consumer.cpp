/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite4_vision/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: granite4_vision_tokenizer TOKENIZER INPUTS");
        std::ifstream tokenizer_file(argv[1]), input(argv[2]);
        trtmc::granite4_vision::Tokenizer tokenizer(nlohmann::json::parse(tokenizer_file));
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

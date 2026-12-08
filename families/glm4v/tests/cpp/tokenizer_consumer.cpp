/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v/runtime/positions.h"
#include "families/glm4v/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: glm4v_tokenizer TOKENIZER INPUTS");
        std::ifstream tokenizer_file(argv[1]), input(argv[2]);
        trtmc::glm4v::Tokenizer tokenizer(nlohmann::json::parse(tokenizer_file));
        const auto requests = nlohmann::json::parse(input);
        nlohmann::json result = {{"ids", nlohmann::json::array()},
                                 {"decoded", nlohmann::json::array()},
                                 {"chat_ids", nlohmann::json::array()},
                                 {"raw_positions", nlohmann::json::array()},
                                 {"chat_positions", nlohmann::json::array()}};
        for (const auto& prompt : requests.at("prompts")) {
            const auto raw = tokenizer.encode_prompt(prompt),
                       chat = tokenizer.encode_prompt(prompt, true);
            result["ids"].push_back(raw);
            result["chat_ids"].push_back(chat);
            result["raw_positions"].push_back(trtmc::glm4v::image_positions(raw, 256).coordinates);
            result["chat_positions"].push_back(
                trtmc::glm4v::image_positions(chat, 256).coordinates);
        }
        result["raw_ids"] = nlohmann::json::array();
        for (const auto& prompt : requests.value("raw_prompts", nlohmann::json::array()))
            result["raw_ids"].push_back(tokenizer.encode(prompt));
        for (const auto& ids : requests.at("decode"))
            result["decoded"].push_back(tokenizer.decode(ids.get<std::vector<std::int32_t>>()));
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

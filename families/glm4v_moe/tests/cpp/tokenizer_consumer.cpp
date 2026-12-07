/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v_moe/runtime/positions.h"
#include "families/glm4v_moe/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: glm4v_moe_tokenizer TOKENIZER INPUTS");
        std::ifstream tokenizer_file(argv[1]), input(argv[2]);
        trtmc::glm4v_moe::Tokenizer tokenizer(nlohmann::json::parse(tokenizer_file));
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
            result["raw_positions"].push_back(
                trtmc::glm4v_moe::image_positions(raw, 128).coordinates);
            result["chat_positions"].push_back(
                trtmc::glm4v_moe::image_positions(chat, 128).coordinates);
        }
        result["templates"] = nlohmann::json::array();
        for (const auto& request : requests.value("templates", nlohmann::json::array())) {
            const auto ids =
                tokenizer.encode_prompt(request.at("prompt"), true, request.at("system_prompt"),
                                        request.at("enable_thinking"));
            result["templates"].push_back(
                {{"ids", ids},
                 {"positions", trtmc::glm4v_moe::image_positions(ids, 128).coordinates}});
        }
        for (const auto& ids : requests.at("decode"))
            result["decoded"].push_back(tokenizer.decode(ids.get<std::vector<std::int32_t>>()));
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

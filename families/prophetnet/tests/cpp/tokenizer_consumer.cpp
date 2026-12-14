/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/prophetnet/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        std::ifstream file(argv[1], std::ios::binary);
        std::ostringstream buffer;
        buffer << file.rdbuf();
        const auto payload = nlohmann::json::parse(std::cin);
        trtmc::prophetnet::Tokenizer tokenizer(buffer.str(),
                                               payload.at("vocab").get<std::int32_t>(), 0);
        auto encoded = nlohmann::json::array();
        for (const auto& prompt : payload.at("prompts"))
            encoded.push_back(tokenizer.encode(prompt.get<std::string>(),
                                               payload.at("capacity").get<std::size_t>()));
        auto decoded = nlohmann::json::array();
        for (const auto& tokens : payload.at("tokens"))
            decoded.push_back(tokenizer.decode(tokens.get<std::vector<std::int32_t>>()));
        std::cout << nlohmann::json{{"ids", encoded}, {"text", decoded}}.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

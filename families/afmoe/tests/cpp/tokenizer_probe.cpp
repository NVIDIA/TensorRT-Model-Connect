/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/afmoe/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 2 && (argc != 3 || std::string_view(argv[2]) != "--raw"))
        return 2;
    try {
        const std::ifstream input(argv[1], std::ios::binary);
        const std::string data{std::istreambuf_iterator<char>{input.rdbuf()}, {}};
        const auto tokenizer = trtmc::afmoe::Tokenizer::create(data);
        if (argc == 3) {
            const std::string prompt{std::istreambuf_iterator<char>{std::cin.rdbuf()}, {}};
            tokenizer->encode(prompt, true, 4096);
            return 0;
        }
        for (std::string line; std::getline(std::cin, line);) {
            const auto request = nlohmann::json::parse(line);
            if (request.is_array()) {
                auto decoded = nlohmann::json::array();
                for (const auto& ids : request)
                    decoded.push_back(tokenizer->decode(ids.get<std::vector<std::int32_t>>()));
                std::cout << decoded.dump() << '\n';
                continue;
            }
            const auto prompt = request.get<std::string>();
            const auto ids = tokenizer->encode(prompt, true, 4096);
            std::cout << nlohmann::json{{"ids", ids}, {"text", tokenizer->decode(ids)}}.dump()
                      << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

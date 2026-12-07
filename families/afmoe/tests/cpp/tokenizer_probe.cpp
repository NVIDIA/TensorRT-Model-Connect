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
    if (argc != 2)
        return 2;
    try {
        const std::ifstream input(argv[1], std::ios::binary);
        const std::string data{std::istreambuf_iterator<char>{input.rdbuf()}, {}};
        const auto tokenizer = trtmc::afmoe::Tokenizer::create(data);
        for (std::string line; std::getline(std::cin, line);) {
            const auto prompt = nlohmann::json::parse(line).get<std::string>();
            const auto ids = tokenizer->encode(prompt, true, 4096);
            std::cout << nlohmann::json{{"ids", ids}, {"text", tokenizer->decode(ids)}}.dump()
                      << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

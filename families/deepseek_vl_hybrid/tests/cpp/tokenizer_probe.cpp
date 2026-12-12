/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl_hybrid/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    std::ifstream file(argv[1], std::ios::binary);
    const std::string data{std::istreambuf_iterator<char>(file), {}};
    const trtmc::deepseek_vl_hybrid::Tokenizer tokenizer(data);
    std::string input;
    while (std::getline(std::cin, input)) {
        const auto value = nlohmann::json::parse(input);
        if (value.is_array()) {
            std::cout
                << nlohmann::json(tokenizer.decode(value.get<std::vector<std::int32_t>>())).dump()
                << '\n';
        } else {
            const auto ids = tokenizer.encode(value.get<std::string>(), 8192);
            std::cout << nlohmann::json{{"ids", ids}, {"text", tokenizer.decode(ids)}}.dump()
                      << '\n';
        }
    }
}

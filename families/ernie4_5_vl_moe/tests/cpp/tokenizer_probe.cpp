/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie4_5_vl_moe/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        std::ifstream file(argv[1], std::ios::binary);
        if (!file)
            throw std::runtime_error("Could not open tokenizer vocabulary");
        const std::string document{std::istreambuf_iterator<char>(file), {}};
        const trtmc::ernie4_5_vl_moe::Tokenizer tokenizer(document);
        nlohmann::json inputs;
        std::cin >> inputs;
        auto result = nlohmann::json::array();
        for (const auto& input : inputs) {
            if (input.is_string())
                result.push_back(tokenizer.encode(input.get<std::string>()));
            else
                result.push_back(tokenizer.decode(input.get<std::vector<int32_t>>()));
        }
        std::cout << result.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

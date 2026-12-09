/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/persimmon/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        std::ifstream source(argv[1], std::ios::binary);
        if (!source)
            throw std::runtime_error("Could not read the Persimmon tokenizer model");
        const std::string serialized{std::istreambuf_iterator<char>(source), {}};
        const trtmc::persimmon::Tokenizer tokenizer(serialized, 262144, 71013);
        for (std::string line; std::getline(std::cin, line);) {
            const auto request = nlohmann::json::parse(line);
            nlohmann::json response;
            for (const auto& value : request) {
                if (value.is_string())
                    response.push_back(tokenizer.encode(value.get<std::string>(), 1024));
                else
                    response.push_back(tokenizer.decode(value.get<std::vector<int32_t>>()));
            }
            std::cout << response.dump() << '\n';
        }
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

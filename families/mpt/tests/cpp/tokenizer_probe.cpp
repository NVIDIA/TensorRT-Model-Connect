/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mpt/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2 && (argc != 3 || std::string_view(argv[2]) != "--raw"))
            throw std::invalid_argument("expected tokenizer.json path");
        std::ifstream file(argv[1], std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open tokenizer.json");
        const std::string data{std::istreambuf_iterator<char>(file), {}};
        const auto tokenizer = trtmc::mpt::Tokenizer::create(data);
        if (argc == 3) {
            const std::string input{std::istreambuf_iterator<char>(std::cin), {}};
            tokenizer->encode(input, 2048);
            return 0;
        }
        const auto prompts = nlohmann::json::parse(std::cin);
        auto results = nlohmann::json::array();
        for (const auto& prompt : prompts) {
            const auto ids = tokenizer->encode(prompt.get<std::string>(), 2048);
            results.push_back({{"ids", ids}, {"text", tokenizer->decode(ids)}});
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

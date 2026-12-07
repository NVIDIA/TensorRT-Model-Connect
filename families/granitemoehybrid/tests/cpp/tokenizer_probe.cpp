/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granitemoehybrid/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3 && argc != 4 && argc != 5)
            throw std::invalid_argument("usage: tokenizer_probe tables vocab [budget [raw_file]]");
        std::ifstream file(argv[1], std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot read tokenizer tables");
        const std::string tables((std::istreambuf_iterator<char>(file)),
                                 std::istreambuf_iterator<char>());
        const trtmc::granitemoehybrid::Tokenizer tokenizer(tables, std::stoi(argv[2]));
        const auto budget = argc >= 4 ? std::stoul(argv[3]) : 8192UL;
        if (argc == 5) {
            std::ifstream prompt_file(argv[4], std::ios::binary);
            if (!prompt_file)
                throw std::runtime_error("cannot read raw prefix");
            const std::string raw((std::istreambuf_iterator<char>(prompt_file)),
                                  std::istreambuf_iterator<char>());
            (void)tokenizer.encode(raw, budget);
            return 0;
        }
        const auto prompts = nlohmann::json::parse(std::cin);
        auto result = nlohmann::json::array();
        for (const auto& prompt : prompts) {
            const auto ids = tokenizer.encode(prompt.get<std::string>(), budget);
            result.push_back({{"ids", ids}, {"decoded", tokenizer.decode(ids)}});
        }
        std::cout << result.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

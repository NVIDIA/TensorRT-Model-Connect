/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/granitemoeshared/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("expected tokenizer.json path");
        std::ifstream file(argv[1], std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open tokenizer.json");
        const std::string data{std::istreambuf_iterator<char>(file), {}};
        const auto tokenizer = trtmc::granitemoeshared::Tokenizer::create(data);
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

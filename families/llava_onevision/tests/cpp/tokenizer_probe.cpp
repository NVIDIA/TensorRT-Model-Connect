/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_onevision/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        std::ifstream input(argv[1]);
        if (!input)
            throw std::runtime_error("Cannot open tokenizer.json");
        const std::string data{std::istreambuf_iterator<char>(input), {}};
        trtmc::llava_onevision::Tokenizer tokenizer(data, 152000);
        const auto questions = nlohmann::json::parse(std::cin);
        auto results = nlohmann::json::array();
        for (const auto& question : questions) {
            const auto ids = tokenizer.encode(question.get_ref<const std::string&>());
            results.push_back({{"ids", ids}, {"text", tokenizer.decode(ids)}});
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

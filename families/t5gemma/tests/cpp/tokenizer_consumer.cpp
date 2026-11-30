/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5gemma/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: test_t5gemma_tokenizer TOKENIZER VOCAB_SIZE");
        std::ifstream file(argv[1], std::ios::binary);
        if (!file)
            throw std::runtime_error("Could not open tokenizer JSON");
        const std::string config{std::istreambuf_iterator<char>(file), {}};
        const trtmc::t5gemma::Tokenizer tokenizer(config, std::stoi(argv[2]));
        const auto input = nlohmann::json::parse(std::cin);
        auto output = nlohmann::json::array();
        for (const auto& entry : input) {
            const auto tokens = entry.is_string() ? tokenizer.encode(entry.get<std::string>(), 512)
                                                  : entry.get<std::vector<std::int32_t>>();
            output.push_back({{"ids", tokens}, {"text", tokenizer.decode(tokens)}});
        }
        std::cout << output.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

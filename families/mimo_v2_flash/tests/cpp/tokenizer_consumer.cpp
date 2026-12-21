/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mimo_v2_flash/runtime/bpe.h"

#include <fstream>
#include <iostream>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: mimo_v2_flash_tokenizer TOKENIZER INPUTS");
        std::ifstream file(argv[1]), input(argv[2]);
        trtmc::mimo_v2_flash::BpeTokenizer tokenizer(nlohmann::json::parse(file));
        auto result = nlohmann::json::array();
        for (const auto& text : nlohmann::json::parse(input)) {
            const auto ids = tokenizer.encode(text);
            result.push_back({{"ids", ids}, {"decoded", tokenizer.decode(ids)}});
        }
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

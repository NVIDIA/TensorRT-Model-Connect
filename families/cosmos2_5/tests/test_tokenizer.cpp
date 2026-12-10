/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) {
        throw std::invalid_argument("Expected a tokenizer.json path");
    }
    std::ifstream checkpoint(argv[1]);
    const std::string json((std::istreambuf_iterator<char>(checkpoint)), {});
    const trtmc::cosmos2_5::Tokenizer tokenizer(json);
    std::string prompt;
    while (std::getline(std::cin, prompt)) {
        const auto ids = tokenizer.encode_prompt(prompt);
        for (auto id : ids) {
            std::cout << id << ' ';
        }
        std::cout << '\n';
    }
}

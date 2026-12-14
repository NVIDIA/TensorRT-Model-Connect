/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/videoprism/runtime/frontend.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc < 3)
        return 2;
    try {
        std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        if (size <= 0 || static_cast<std::size_t>(size) > trtmc::videoprism::kMaxTokenizerBytes)
            throw std::invalid_argument("unexpected tokenizer file size");
        file.seekg(0);
        std::string json(static_cast<std::size_t>(size), '\0');
        if (!file.read(json.data(), size))
            throw std::runtime_error("could not read tokenizer");
        const trtmc::videoprism::Tokenizer tokenizer(json);
        for (int i = 2; i < argc; ++i) {
            const auto result = tokenizer.encode(argv[i]);
            for (std::size_t token = 0; token < result.ids.size(); ++token) {
                if (token)
                    std::cout << ' ';
                std::cout << result.ids[token] << ':' << (result.padding[token] == 0.0F);
            }
            std::cout << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

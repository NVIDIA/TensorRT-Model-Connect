/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vits/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("expected vocabulary and text fixtures");
        std::ifstream vocabulary(argv[1]), texts(argv[2]);
        const auto vocab = nlohmann::json::parse(vocabulary);
        trtmc::vits::Tokenizer tokenizer(vocab.get<std::unordered_map<std::string, std::int32_t>>(),
                                         512);
        const auto inputs = nlohmann::json::parse(texts);
        nlohmann::json output = nlohmann::json::array();
        for (const auto& text : inputs)
            output.push_back(tokenizer.encode(text.get<std::string>()));
        std::cout << output.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

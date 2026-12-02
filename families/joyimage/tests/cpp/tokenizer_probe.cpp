/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/joyimage/runtime/nfc.h"
#include "families/joyimage/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        std::ifstream input(argv[1], std::ios::binary);
        if (!input)
            throw std::runtime_error("cannot open tokenizer JSON");
        const std::string bytes((std::istreambuf_iterator<char>(input)), {});
        auto tokenizer = trtmc::joyimage::CreateBpeTokenizer(bytes.data(), bytes.size(), false,
                                                             std::stoi(argv[2]));
        if (!tokenizer)
            throw std::runtime_error("invalid tokenizer");
        const auto prompts = nlohmann::json::parse(std::cin).get<std::vector<std::string>>();
        auto result = nlohmann::json::array();
        for (const auto& prompt : prompts)
            result.push_back(tokenizer->encode(trtmc::joyimage::normalize_nfc(prompt)));
        std::cout << result.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/jetmoe/runtime/tokenizer.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2)
        throw std::invalid_argument("Usage: tokenizer_check TOKENIZER_JSON");
    std::ifstream file(argv[1]);
    if (!file)
        throw std::runtime_error("Could not open the tokenizer");
    const std::string state{std::istreambuf_iterator<char>(file), {}};
    const trtmc::jetmoe::Tokenizer tokenizer(state, 32000);
    const auto request = nlohmann::json::parse(std::cin);
    nlohmann::json result = nlohmann::json::array();
    for (const auto& item : request) {
        if (item.is_string())
            result.push_back(tokenizer.encode(item.get<std::string>(), 4096));
        else if (item.is_array())
            result.push_back(tokenizer.decode(item.get<std::vector<std::int32_t>>()));
        else {
            const auto invalid_utf8 = item.at("invalid_utf8").get<bool>();
            const auto text = invalid_utf8 ? std::string("\xC0\x80") : std::string("abc");
            const std::size_t budget = invalid_utf8 ? 4096 : 1;
            try {
                static_cast<void>(tokenizer.encode(text, budget));
                throw std::runtime_error("Encoder accepted an invalid request");
            } catch (const std::invalid_argument& error) {
                result.push_back(error.what());
            }
        }
    }
    std::cout << result.dump() << '\n';
}

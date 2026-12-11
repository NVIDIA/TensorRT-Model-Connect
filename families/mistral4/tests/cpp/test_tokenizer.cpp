/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mistral4/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        std::ifstream file(argv[1], std::ios::binary);
        std::string raw((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        auto tokenizer = trtmc::mistral4::CreateBpeTokenizer(raw.data(), raw.size(), false);
        nlohmann::json cases;
        std::ifstream(argv[2]) >> cases;
        for (const auto& item : cases) {
            const auto ids = item.at("ids").get<std::vector<int32_t>>();
            if (item.contains("text")) {
                const auto text = item.at("text").get<std::string>();
                const auto encoded = tokenizer->encode(text);
                if (encoded != ids) {
                    std::cerr << "Token mismatch for " << text << ": " << nlohmann::json(encoded)
                              << '\n';
                    return 1;
                }
            }
            const auto expected = item.contains("decoded") ? item.at("decoded").get<std::string>()
                                                           : item.at("text").get<std::string>();
            if (tokenizer->decode(ids) != expected)
                return 1;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

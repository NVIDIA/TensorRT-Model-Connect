/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fsmt/runtime/geometry.h"
#include "families/fsmt/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            return 2;
        std::ifstream stream(argv[1], std::ios::binary);
        if (!stream)
            return 2;
        const std::string payload{std::istreambuf_iterator<char>(stream), {}};
        const auto request = nlohmann::json::parse(std::cin);
        const trtmc::fsmt::Tokenizer tokenizer(payload, request.at("vocab").get<std::size_t>());
        nlohmann::json result = nlohmann::json::object();
        for (const auto& text : request.at("prompts")) {
            const auto ids = tokenizer.encode(text.get<std::string>(), 1024);
            result["ids"].push_back(ids);
            result["masks"].push_back(trtmc::fsmt::source_attention_mask(ids, true));
        }
        for (const auto& tokens : request.at("tokens"))
            result["text"].push_back(tokenizer.decode(tokens.get<std::vector<std::int32_t>>()));
        std::cout << result.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

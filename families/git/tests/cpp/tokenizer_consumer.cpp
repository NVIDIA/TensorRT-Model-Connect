/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/git/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: git_tokenizer TOKENIZER_JSON REQUESTS_JSON");
        std::ifstream data(argv[1], std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(data)),
                                std::istreambuf_iterator<char>());
        auto tokenizer = trtmc::git::CreateWordPieceTokenizer(bytes.data(), bytes.size(), true);
        std::ifstream input(argv[2]);
        const auto requests = nlohmann::json::parse(input);
        nlohmann::json encoded = nlohmann::json::array(), decoded = nlohmann::json::array();
        for (const auto& text : requests.at("texts"))
            encoded.push_back(tokenizer->encode(text.get<std::string>()));
        for (const auto& ids : requests.at("ids"))
            decoded.push_back(tokenizer->decode(ids.get<std::vector<std::int32_t>>()));
        std::cout << nlohmann::json{{"encoded", encoded}, {"decoded", decoded}}.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

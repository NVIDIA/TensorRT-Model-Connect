/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kosmos2/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

std::string read(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot read tokenizer fixture");
    return {std::istreambuf_iterator<char>(file), {}};
}
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: kosmos2_tokenizer NORMALIZER ENCODER DESCRIPTION REQUESTS");
        const auto description = nlohmann::json::parse(read(argv[3]));
        trtmc::kosmos2::Tokenizer tokenizer(read(argv[1]), read(argv[2]), description, 512, 64);
        const auto requests = nlohmann::json::parse(read(argv[4]));
        nlohmann::json result{{"ids", nlohmann::json::array()},
                              {"decoded", nlohmann::json::array()}};
        for (const auto& text : requests.at("prompts"))
            result["ids"].push_back(tokenizer.encode_prompt(text.get<std::string>()));
        for (const auto& ids : requests.at("decode"))
            result["decoded"].push_back(tokenizer.decode(ids.get<std::vector<std::int32_t>>()));
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

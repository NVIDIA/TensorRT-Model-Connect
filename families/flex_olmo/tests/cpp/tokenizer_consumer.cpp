/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/flex_olmo/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: flex_olmo_tokenizer TOKENIZER REQUESTS_JSON");
        std::ifstream tokenizer_file(argv[1]);
        const std::string document((std::istreambuf_iterator<char>(tokenizer_file)),
                                   std::istreambuf_iterator<char>());
        trtmc::flex_olmo::Tokenizer tokenizer(document, 100352);
        std::ifstream input(argv[2]);
        const auto requests = nlohmann::json::parse(input);
        auto result = nlohmann::json::object();
        result["prompts"] = nlohmann::json::array();
        for (const auto& prompt : requests.at("prompts"))
            result["prompts"].push_back(tokenizer.encode(prompt));
        result["ids"] = nlohmann::json::array();
        for (const auto& ids : requests.at("ids"))
            result["ids"].push_back(tokenizer.decode(ids));
        for (const auto& bytes : requests.at("invalid_utf8")) {
            std::string invalid;
            for (const auto& byte : bytes)
                invalid.push_back(static_cast<char>(byte.get<unsigned char>()));
            bool rejected = false;
            try {
                (void)tokenizer.encode(invalid);
            } catch (const std::invalid_argument& error) {
                rejected = std::string_view(error.what()).find("UTF-8") != std::string_view::npos;
            }
            if (!rejected)
                throw std::runtime_error("FlexOlmo tokenizer accepted malformed UTF-8");
        }
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

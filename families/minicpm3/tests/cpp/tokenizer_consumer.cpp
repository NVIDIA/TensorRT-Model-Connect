/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/minicpm3/runtime/tokenizer.h"
#include "trtmc/control.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        const bool bundled = argc == 4 && std::string_view(argv[1]) == "--bundle";
        if (argc != 3 && !bundled)
            throw std::invalid_argument("usage: minicpm3_tokenizer TOKENIZER_JSON TEXTS_JSON or "
                                        "--bundle BUNDLE TEXTS_JSON");
        std::unique_ptr<trtmc::minicpm3::ITokenizer> tokenizer;
        if (bundled) {
            auto section = trtmc::Bundle::open(argv[2]).read_section("tokenizer.json");
            const auto bytes = section.bytes();
            tokenizer = trtmc::minicpm3::CreateBpeTokenizer(
                reinterpret_cast<const char*>(bytes.data()), bytes.size(), true);
        } else {
            std::ifstream input(argv[1], std::ios::binary);
            const std::string data((std::istreambuf_iterator<char>(input)),
                                   std::istreambuf_iterator<char>());
            tokenizer = trtmc::minicpm3::CreateBpeTokenizer(data.data(), data.size(), true);
        }
        std::ifstream texts(argv[argc - 1]);
        const auto requests = nlohmann::json::parse(texts);
        nlohmann::json output = nlohmann::json::array();
        for (const auto& text : requests)
            output.push_back(tokenizer->encode(text.get<std::string>()));
        std::cout << output.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

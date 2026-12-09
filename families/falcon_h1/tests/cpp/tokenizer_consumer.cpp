/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/falcon_h1/runtime/tokenizer.h"
#include "trtmc/bundle.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "--bundle"))
            throw std::invalid_argument(
                "usage: falcon_h1_tokenizer TOKENIZER_OR_BUNDLE TEXTS_JSON [--bundle]");
        std::string data;
        if (argc == 4) {
            trtmc::BundleReader bundle(argv[1]);
            const auto section = bundle.read_section("tokenizer.json");
            data.assign(section.begin(), section.end());
        } else {
            std::ifstream file(argv[1], std::ios::binary);
            data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        }
        auto tokenizer = trtmc::falcon_h1::CreateBpeTokenizer(data.data(), data.size(), true);
        std::ifstream texts(argv[2]);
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

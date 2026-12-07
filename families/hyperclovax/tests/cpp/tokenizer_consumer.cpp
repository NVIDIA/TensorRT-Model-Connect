/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hyperclovax/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: hyperclovax_tokenizer TOKENIZER_JSON TEXTS_JSON");
        std::ifstream input(argv[1], std::ios::binary);
        const std::string data((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
        auto tokenizer = trtmc::hyperclovax::CreateBpeTokenizer(data.data(), data.size(), true);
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

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pegasus_x/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("Usage: pegasus_x_tokenizer <tokenizer.json> <vocab-size>");
        std::ifstream artifact(argv[1], std::ios::binary);
        if (!artifact)
            throw std::runtime_error("Cannot open PEGASUS-X tokenizer artifact");
        const std::string data{std::istreambuf_iterator<char>(artifact), {}};
        const auto tokenizer = trtmc::pegasus_x::CreateUnigramTokenizer(data.data(), data.size(),
                                                                        std::stoi(argv[2]), true);
        for (const char* invalid : {"\xc2", "\x80", "\xc0\x80"}) {
            bool rejected = false;
            try {
                (void)tokenizer->encode(invalid);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("PEGASUS-X accepted malformed UTF-8");
        }
        nlohmann::json requests;
        std::cin >> requests;
        nlohmann::json responses = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto ids = tokenizer->encode(request.get<std::string>());
            responses.push_back({{"ids", ids}, {"text", tokenizer->decode(ids)}});
        }
        std::cout << responses.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

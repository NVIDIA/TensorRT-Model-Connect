/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v4/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error(std::string("Cannot open file: ") + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr
            << "usage: tokenizer_probe <tokenizer.json> <prompts.json> [--decode-ids <ids.json>]\n";
        return 2;
    }
    try {
        const auto tok_json = read_file(argv[1]);
        auto tok = trtmc::deepseek_v4::Tokenizer::create(tok_json);
        if (std::string(argv[2]) == "--decode-ids") {
            if (argc < 4)
                throw std::runtime_error("missing ids.json path after --decode-ids");
            const auto seqs = nlohmann::json::parse(read_file(argv[3]));
            nlohmann::json out = nlohmann::json::array();
            for (const auto& item : seqs) {
                const auto ids = item.get<std::vector<std::int32_t>>();
                out.push_back(tok->decode(ids));
            }
            std::cout << out.dump() << "\n";
            return 0;
        }
        const auto prompts = nlohmann::json::parse(read_file(argv[2]));
        nlohmann::json out = nlohmann::json::array();
        for (const auto& item : prompts) {
            const auto text = item.get<std::string>();
            const auto ids = tok->encode(text, true);
            const auto decoded = tok->decode(ids);
            out.push_back({{"ids", ids}, {"decoded", decoded}});
        }
        std::cout << out.dump() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}

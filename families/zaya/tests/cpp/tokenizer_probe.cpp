/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zaya/runtime/tokenizer.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error(std::string("failed to open ") + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "usage: zaya_tokenizer_probe <tables.json> <vocab> <bos> "
                     "[budget|--decode-all] [raw_file]\n";
        return 2;
    }
    try {
        const auto tables = read_file(argv[1]);
        const auto vocab = static_cast<std::int32_t>(std::strtol(argv[2], nullptr, 10));
        const auto bos = static_cast<std::int32_t>(std::strtol(argv[3], nullptr, 10));
        trtmc::zaya::Tokenizer tokenizer(tables, vocab, bos);

        if (argc == 5 && std::string_view(argv[4]) == "--decode-all") {
            nlohmann::json decoded = nlohmann::json::array();
            const auto count = tokenizer.vocabulary_size();
            for (std::int32_t id = 0; id < count; ++id)
                decoded.push_back(tokenizer.decode({id}));
            std::cout << decoded.dump() << '\n';
            return 0;
        }

        const std::size_t budget =
            argc >= 5 ? static_cast<std::size_t>(std::strtoull(argv[4], nullptr, 10)) : 8192;

        if (argc == 6) {
            const auto raw = read_file(argv[5]);
            const auto ids = tokenizer.encode(raw, budget);
            std::cout << nlohmann::json{{"ids", ids}}.dump() << '\n';
            return 0;
        }

        std::ostringstream stdin_buf;
        stdin_buf << std::cin.rdbuf();
        const auto prompts = nlohmann::json::parse(stdin_buf.str());
        nlohmann::json results = nlohmann::json::array();
        for (const auto& item : prompts) {
            const auto text = item.get<std::string>();
            const auto raw_ids = tokenizer.encode_raw(text, budget);
            const auto ids = tokenizer.encode(text, budget);
            const auto decoded = tokenizer.decode(ids);
            results.push_back(
                nlohmann::json{{"raw_ids", raw_ids}, {"ids", ids}, {"decoded", decoded}});
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}

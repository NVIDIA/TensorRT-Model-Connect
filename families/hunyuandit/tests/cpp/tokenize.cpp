/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuandit/runtime/t5_tokenizer.h"
#include "families/hunyuandit/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {

std::string read_asset(const char* path) {
    std::ifstream stream(path);
    if (!stream)
        throw std::runtime_error("Could not read the tokenizer asset");
    return {std::istreambuf_iterator<char>(stream), {}};
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4)
        return 2;
    try {
        const auto bert_asset = read_asset(argv[1]);
        const auto t5_asset = read_asset(argv[2]);
        const auto bert =
            trtmc::hunyuandit::CreateWordPieceTokenizer(bert_asset.data(), bert_asset.size());
        const trtmc::hunyuandit::T5Tokenizer t5(t5_asset.data(), t5_asset.size());
        if (argc == 4) {
            const std::string_view mode(argv[3]);
            if (mode != "--invalid-utf8" && mode != "--oversize")
                return 2;
            const std::string broken =
                mode == "--invalid-utf8" ? std::string(1, static_cast<char>(0xff))
                                         : std::string(trtmc::hunyuandit::kMaxPromptBytes + 1, 'a');
            try {
                bert->encode_padded(broken);
                throw std::logic_error("BERT accepted malformed prompt");
            } catch (const std::invalid_argument&) {
            }
            try {
                t5.encode_padded(broken, trtmc::hunyuandit::kT5TokenCount);
                throw std::logic_error("T5 accepted malformed prompt");
            } catch (const std::invalid_argument&) {
            }
            return 0;
        }
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto text = nlohmann::json::parse(line).get<std::string>();
            const auto a = bert->encode_padded(text);
            const auto b = t5.encode_padded(text, trtmc::hunyuandit::kT5TokenCount);
            std::cout << nlohmann::json{{"bert", {{"ids", a.ids}, {"mask", a.mask}}},
                                        {"t5", {{"ids", b.ids}, {"mask", b.mask}}}}
                             .dump()
                      << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

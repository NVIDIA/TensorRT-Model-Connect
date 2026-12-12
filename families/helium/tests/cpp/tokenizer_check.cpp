/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/helium/runtime/tokenizer.h"

#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>

namespace {

void self_test() {
    using Json = nlohmann::json;
    Json pieces = Json::array({{"<unk>", 0.0},
                               {"<s>", 0.0},
                               {"</s>", 0.0},
                               {"<pad>", 0.0},
                               {"\n", 0.0},
                               {"▁", -10.0},
                               {"A", -10.0},
                               {"▁A", -1.0}});
    const std::string_view digits = "0123456789ABCDEF";
    std::array<std::int32_t, 256> byte_ids{};
    for (std::size_t byte = 0; byte < byte_ids.size(); ++byte) {
        if (byte == 10)
            continue;
        const std::string piece{'<', '0', 'x', digits[byte / 16], digits[byte % 16], '>'};
        byte_ids[byte] = static_cast<std::int32_t>(pieces.size());
        pieces.push_back({piece, -10.0});
    }
    const auto alias = static_cast<std::int32_t>(pieces.size());
    pieces.push_back({"<0x-0>", -10.0});
    pieces.push_back({"<0x+1>", -10.0});
    pieces.push_back({"<0xab>", -10.0});
    const auto payload = Json{{"pieces", pieces}, {"added_ids", {1, 2, 3, 4}}}.dump();
    const trtmc::helium::Tokenizer tokenizer(payload, static_cast<std::int32_t>(pieces.size()));
    const std::vector<std::int32_t> paths{1, 7, 4, 7};
    if (tokenizer.encode("A\nA", 4) != paths || tokenizer.decode(paths) != "A\n A")
        throw std::runtime_error("Helium Unigram path, BOS or newline mismatch");
    if (tokenizer.decode({byte_ids[0x61], byte_ids[0xff]}) != "��" ||
        tokenizer.decode({byte_ids[0xc3], byte_ids[0xa9]}) != "é")
        throw std::runtime_error("Helium byte fallback mismatch");
    if (tokenizer.decode({alias}) != "<0x-0>" || tokenizer.decode({alias + 1}) != "\x01" ||
        tokenizer.decode({alias + 2}) != "�")
        throw std::runtime_error("Helium byte fallback spelling disagrees with Tokenizers");
    try {
        tokenizer.encode("A\nA", 3);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Helium did not enforce the token budget");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        if (std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        std::ifstream source(argv[1], std::ios::binary);
        const std::string tokenizer_json((std::istreambuf_iterator<char>(source)), {});
        const auto query = nlohmann::json::parse(std::cin);
        const trtmc::helium::Tokenizer tokenizer(tokenizer_json, query.at("vocab_size"));
        nlohmann::json encoded = nlohmann::json::array();
        nlohmann::json decoded = nlohmann::json::array();
        for (const auto& input : query.at("text"))
            encoded.push_back(tokenizer.encode(input.get<std::string>(), query.at("budget")));
        for (const auto& ids : query.at("ids"))
            decoded.push_back(tokenizer.decode(ids.get<std::vector<std::int32_t>>()));
        std::cout << nlohmann::json{{"encoded", encoded}, {"decoded", decoded}};
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

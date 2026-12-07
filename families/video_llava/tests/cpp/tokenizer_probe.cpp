/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/video_llava/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: video_llava_tokenizer_probe TOKENIZER.json INPUTS.json\n";
        return 2;
    }
    try {
        std::ifstream tok_file(argv[1], std::ios::binary);
        if (!tok_file)
            throw std::runtime_error("Cannot open tokenizer.json");
        const std::string tok_json{std::istreambuf_iterator<char>(tok_file),
                                   std::istreambuf_iterator<char>()};
        trtmc::video_llava::Tokenizer tokenizer(tok_json, 262144);

        std::ifstream in_file(argv[2], std::ios::binary);
        if (!in_file)
            throw std::runtime_error("Cannot open inputs JSON");
        const auto payload = nlohmann::json::parse(in_file);

        nlohmann::json output = nlohmann::json::object();
        nlohmann::json encoded = nlohmann::json::array();
        for (const auto& text : payload.at("texts")) {
            const auto ids = tokenizer.encode(text.get<std::string>());
            encoded.push_back({{"ids", ids}, {"text", tokenizer.decode(ids)}});
        }
        output["encoded"] = std::move(encoded);
        if (payload.contains("decode_ids")) {
            nlohmann::json decoded = nlohmann::json::array();
            for (const auto& id_list : payload.at("decode_ids"))
                decoded.push_back(tokenizer.decode(id_list.get<std::vector<int32_t>>()));
            output["decoded"] = std::move(decoded);
        }
        std::cout << output.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

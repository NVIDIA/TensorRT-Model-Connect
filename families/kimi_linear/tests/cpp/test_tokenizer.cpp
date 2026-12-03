/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kimi_linear/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    std::ifstream file(argv[1]);
    const std::string data((std::istreambuf_iterator<char>(file)), {});
    const auto tokenizer = trtmc::CreateBpeTokenizer(data.data(), data.size(), false);
    nlohmann::json request;
    std::cin >> request;
    auto results = nlohmann::json::array();
    for (const auto& text : request.at("texts")) {
        const auto ids = tokenizer->encode(text.get<std::string>());
        results.push_back({{"ids", ids}, {"decoded", tokenizer->decode(ids)}});
    }
    auto decoded = nlohmann::json::array();
    for (const auto& ids : request.at("decode_ids"))
        decoded.push_back(tokenizer->decode(ids.get<std::vector<int32_t>>()));
    std::cout << nlohmann::json{{"texts", results}, {"decoded", decoded}}.dump() << '\n';
}

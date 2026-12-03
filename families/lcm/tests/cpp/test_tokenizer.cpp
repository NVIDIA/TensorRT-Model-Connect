/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/lcm/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc == 1) {
        const auto valid = nlohmann::json::parse(
            R"({"model":{"vocab":{"a":0},"merges":[]},"added_tokens":[{"content":"cat","id":1}]})");
        const auto original = valid.dump();
        const auto accepted = trtmc::CreateBpeTokenizer(original.data(), original.size(), false);
        if (accepted->encode("cat") != std::vector<int32_t>{1})
            return 1;
        for (const auto* field : {"id", "content", "single_word"}) {
            auto value = valid;
            if (std::string(field) == "single_word")
                value["added_tokens"][0][field] = true;
            else
                value["added_tokens"][0].erase(field);
            const auto raw = value.dump();
            bool rejected = false;
            try {
                trtmc::CreateBpeTokenizer(raw.data(), raw.size(), false);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                return 1;
        }
        return 0;
    }
    if (argc != 2)
        return 2;
    std::ifstream file(argv[1]);
    const std::string data((std::istreambuf_iterator<char>(file)), {});
    const auto tokenizer = trtmc::CreateBpeTokenizer(data.data(), data.size(), false);
    nlohmann::json input;
    std::cin >> input;
    auto output = nlohmann::json::array();
    for (const auto& text : input)
        output.push_back(tokenizer->encode(text.get<std::string>()));
    std::cout << output.dump() << '\n';
}

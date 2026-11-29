/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5/runtime/tokenizer.h"

#include <cstdint>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

int main() {
    const nlohmann::json fixture = {
        {"model",
         {{"type", "Unigram"},
          {"unk_id", 0},
          {"vocab",
           nlohmann::json::array({{"<unk>", 0.0}, {u8"\u2581", 0.0}, {"a", -1.0}, {"b", -2.0}})}}},
        {"pre_tokenizer", {{"type", "Metaspace"}, {"add_prefix_space", true}}},
    };
    const auto data = fixture.dump();
    const auto tokenizer = trtmc::CreateUnigramTokenizer(data.data(), data.size(), false);
    const std::vector<std::pair<std::string, std::vector<std::int32_t>>> cases = {
        {"??", {1, 0}},
        {u8"\u65e5\u672c\u8a9e", {1, 0}},
        {u8"\U0001f600\U0001f601", {1, 0}},
        {"?a??b?", {1, 0, 2, 0, 3, 0}},
        {"a??a", {1, 2, 0, 2}},
        {"? ?", {1, 0, 1, 0}},
        {"aaa", {1, 2, 2, 2}},
        {"<unk><unk>", {1, 0, 0}},
        {"?<unk>?", {1, 0, 0, 0}},
        {"", {}},
    };
    int failures = 0;
    for (const auto& [text, expected] : cases) {
        const auto actual = tokenizer->encode(text);
        if (actual != expected) {
            std::cerr << text << ": expected " << nlohmann::json(expected).dump() << ", got "
                      << nlohmann::json(actual).dump() << '\n';
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
